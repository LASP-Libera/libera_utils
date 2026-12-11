"""Module for manual processing requests to the SDC

A manual processing request asks the SDC to run some processing steps (nodes of the processing DAG) on some
applicable dates. Both CLIs here, ``manual-processing`` and ``step-function-trigger``, send one
``ManualProcessingEventDetail`` event to the SDC central EventBridge bus (the ``LiberaSDCEventBus``). The SDC checks it
against the DAG and starts one run per date, or rejects it.

The event's source names who sent it: ``processing-request.<team>`` for an L2 team, where ``<team>`` is the team's L2
role name lowercased, or ``processing-request.admin`` for SDC developers and CI. The caller's own login (its base
role, read before any role is assumed) decides which:

- an L2 developer login (``L2_DEVELOPER_LOGIN_ROLES``): the start steps decide the team
  (``ProcessingStepIdentifier.l2_team_iam_role``); every one must belong to one L2 team. The CLI assumes that team's
  role, which AWS allows only for the team's members, and sends the team's source. IAM lets a team role send only its
  own source, so the sensor can trust the source.
- any other role sign-in, an admin login (SDC developers and CI): the CLI sends the admin source with that sign-in, for
  any start steps. IAM decides whether the sign-in may send it; when AWS refuses, the error names the sign-in's role
  and what to do next.

Nothing answers an EventBridge event, so the SDC writes its answer to a CloudWatch log stream named after the
request's ``request_id``, in the request log (``REQUEST_LOG_GROUP_NAME``). ``--verify`` reads it.
Input products are assumed to already be ingested into the SDC.

The CLI checks what it can without the DAG: step ids and product ids are valid, version specs parse, dates are real.
The SDC checks the rest (the team owns every node in the run, each pinned node is in the run, each pinned product
is an input of its node), so a request the CLI sends can still be rejected; ``--verify`` shows why.
"""

import argparse
import json
import logging
import re
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Any

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError
from cloudpathlib import AnyPath
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool, TypeAdapter
from ulid import ULID

from libera_utils.aws.s3_utilities import FILE_METADATA_TABLE_PARTIAL_NAME
from libera_utils.aws.utils import (
    L2_DEVELOPER_ROLE_PATH,
    SDC_EVENT_BUS_PARTIAL_NAME,
    find_dynamodb_table_in_account_by_partial_name,
    find_event_bus_in_account_by_partial_name,
    get_l2_team_role_session,
)
from libera_utils.constants import DataLevel, DataProductIdentifier, PartitionScheme, ProcessingStepIdentifier
from libera_utils.logutil import configure_task_logging
from libera_utils.time import to_date

logger = logging.getLogger(__name__)

# These values are part of the manual processing request contract with the SDC (libera_cdk). The SDC's EventBridge
# rule routes events whose source starts with the prefix to its manual request handling.
PROCESSING_REQUEST_SOURCE_PREFIX = "processing-request."
MANUAL_PROCESSING_EVENT_DETAIL_TYPE = "ManualProcessingEventDetail"
# The team name of SDC developers and CI, who may request any node.
ADMIN_TEAM = "admin"

# Base roles (the role in a login's caller identity ARN, before any role is assumed) of L2 developer logins: the L2
# developers' SSO permission set (``l2-base-role-name`` in libera_cdk's cdk.json, one per account), and the stand-in
# base role test accounts deploy (``LiberaL2TestBaseRole``). Any other role sign-in is an admin login.
L2_DEVELOPER_LOGIN_ROLES = (
    re.compile(r"AWSReservedSSO_Proj-libera-sdc-[\w-]+-L2-devs_\w+"),
    re.compile(r"LiberaL2TestBaseRole"),
)

# The CloudWatch log group the SDC answers each request in, one log stream per request id.
REQUEST_LOG_GROUP_NAME = "dagster-manual-request-log"


class RequestLogStatus(StrEnum):
    """The ``status`` of a request log entry, one JSON line of a request's log stream.

    The SDC writes ``accepted`` then ``runs`` for an accepted request, or ``rejected``, and ``failed`` for each of its
    runs that fails. A ``failed`` entry with ``will_retry`` true is a failure Dagster retries; its retry is a new run
    whose ``root_run_id`` is the first run's id.
    """

    ACCEPTED = "accepted"
    RUNS = "runs"
    REJECTED = "rejected"
    FAILED = "failed"


# File Metadata keys the archived-products check reads: a product's files for one day are its partition records
# (SK ``PARTITION#<date>``, written only once a file is archived) on the product search index, and a file's base
# record (SK ``#``) names the run that produced it in ``job-id``, the run's id (a retry keeps its first run's id).
PRODUCT_SEARCH_INDEX_NAME = "product-search-index"
PARTITION_SORT_KEY_PREFIX = "PARTITION#"
BASE_RECORD_SORT_KEY = "#"

# Prefix of the campaign id a request gets when none is given: the prefix plus the current UTC time.
DEFAULT_CAMPAIGN_PREFIX = "manual-requests-"
# How long --verify waits for an answer by default. The SDC reads requests every ~30 s and writes the run ids one read
# after accepting, so this covers a few reads plus queue delay.
DEFAULT_VERIFY_WAIT_SECONDS = 120
# How long to wait between request log polls when verifying.
VERIFY_POLL_INTERVAL_SECONDS = 5


def _check_version_spec(spec: str | list[str]) -> str | list[str]:
    """Check that a version spec parses: a PEP 440 specifier string, or a list of exact versions.

    Parameters
    ----------
    spec : str | list[str]
        A PEP 440 specifier (e.g. ``"==1.2.0"``), or a list of exact versions (e.g. ``["1.2.2", "2.3.1"]``).

    Returns
    -------
    str | list[str]
        ``spec``, unchanged.

    Raises
    ------
    ValueError
        If the specifier or a version doesn't parse.
    """
    if isinstance(spec, str):
        SpecifierSet(spec)
    else:
        for version in spec:
            Version(version)
    return spec


# A version spec, as the SDC's DAG config takes it: a PEP 440 specifier string (e.g. ">=1.0.0,<2.0.0" or "==1.2.0")
# or a list of exact versions (e.g. ["1.2.2", "2.3.1"]).
VersionSpec = Annotated[str | list[str], AfterValidator(_check_version_spec)]


class NodeVersionPins(BaseModel):
    """One node's settings in a request's ``run_config``: its version pins, and ``force``; each field left out keeps
    the DAG's own setting.

    The SDC validates each request's ``run_config`` with libera_cdk's own ``ManualRequestRunConfig``, which is the
    authoritative definition of this shape. This model mirrors it, so a change to that model needs the same change
    here.

    Parameters
    ----------
    algorithm_version : str | list[str] | None
        The node's algorithm image version spec, in place of the DAG's ``algorithm-version``.
    input_version_specs : dict[DataProductIdentifier, str | list[str] | None]
        Version specs for some of the node's own inputs, keyed by product id, in place of the DAG's ``version``.
    force : bool
        Write the node's product from the data present, skipping its day coverage check. Only an L1A step takes it.
        Must be a JSON boolean. Defaults to False.
    """

    model_config = ConfigDict(extra="forbid")

    algorithm_version: VersionSpec | None = None
    input_version_specs: dict[DataProductIdentifier, VersionSpec | None] = Field(default_factory=dict)
    force: StrictBool = False


# A request's run_config: one entry per pinned node, a start step or a node downstream of one.
RunConfig = dict[ProcessingStepIdentifier, NodeVersionPins]
_RUN_CONFIG_ADAPTER = TypeAdapter(RunConfig)


def parse_run_config(value: str) -> RunConfig:
    """Parse a ``--run-config`` value: a JSON object, or the path to a JSON file holding one.

    The object maps each pinned node to its pins, e.g.
    ``{"l2-cf-cam": {"algorithm_version": "==1.4.0", "input_version_specs": {"RAD-4CH": "==3.1.0"}}}``, and an L1A
    step may set ``"force": true``.

    Parameters
    ----------
    value : str
        The JSON text (it starts with ``{``), or a local or S3 path to a JSON file.

    Returns
    -------
    dict[ProcessingStepIdentifier, NodeVersionPins]
        The pins, keyed by node.

    Raises
    ------
    ValueError
        If the JSON doesn't parse, a node id, product id or version spec is not valid, or ``force`` is not a
        boolean.
    """
    text = value if value.lstrip().startswith("{") else AnyPath(value).read_text()
    return _RUN_CONFIG_ADAPTER.validate_json(text)


def expand_date_range(start_date: str | date | datetime, end_date: str | date | datetime) -> list[date]:
    """Return every date from ``start_date`` through ``end_date``, both included.

    Parameters
    ----------
    start_date : str | datetime.date | datetime.datetime
        The first date.
    end_date : str | datetime.date | datetime.datetime
        The last date.

    Returns
    -------
    list[datetime.date]
        Each date of the range, in order.

    Raises
    ------
    ValueError
        If a date is a string that is not a real date, or ``end_date`` is before ``start_date``.
    """
    start, end = to_date(start_date), to_date(end_date)
    if end < start:
        raise ValueError(f"End date {end.isoformat()} is before start date {start.isoformat()}.")
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def get_login_role(identity_arn: str) -> str:
    """Return the role a user signed in with, from their caller identity ARN.

    Parameters
    ----------
    identity_arn : str
        The caller identity ARN of the sign-in, e.g.
        ``arn:aws:sts::<account>:assumed-role/AWSReservedSSO_AWSAdministratorAccess_b26f.../<email>``.

    Returns
    -------
    str
        The role, e.g. ``AWSReservedSSO_AWSAdministratorAccess_b26f...``.

    Raises
    ------
    ValueError
        If the sign-in is not through a role (e.g. an IAM user).
    """
    resource = identity_arn.split(":", 5)[-1]
    if not resource.startswith("assumed-role/"):
        raise ValueError(
            f"Tried to sign in as {identity_arn}, which is not a role sign-in (e.g. an IAM user). Sign in with your AWS "
            "SSO login and pass its profile with --profile."
        )
    return resource.split("/")[1]


def is_admin_login(identity_arn: str) -> bool:
    """Return whether a role sign-in is an admin login: any that is not an L2 developer login.

    An L2 developer login is one in ``L2_DEVELOPER_LOGIN_ROLES``; any other role sign-in, such as an SDC developer's or
    CI's, is an admin login. IAM, not this check, decides what an admin login may do.

    Parameters
    ----------
    identity_arn : str
        The caller identity ARN of the login, before any role is assumed.

    Returns
    -------
    bool
        True for an admin login, False for an L2 developer login.

    Raises
    ------
    ValueError
        If the sign-in is not through a role (e.g. an IAM user).
    """
    role = get_login_role(identity_arn)
    return not any(pattern.fullmatch(role) for pattern in L2_DEVELOPER_LOGIN_ROLES)


def get_team_for_steps(start_processing_step_ids: list[ProcessingStepIdentifier]) -> str:
    """Return the L2 team that owns these start steps, for an L2 developer's request.

    Parameters
    ----------
    start_processing_step_ids : list[ProcessingStepIdentifier]
        The request's start steps.

    Returns
    -------
    str
        The L2 team role name (e.g. ``"L2-CloudFraction"``) that owns every step.

    Raises
    ------
    ValueError
        If a step is SDC-owned (no L2 team owns it), or the steps belong to more than one team.
    """
    owners = {step.l2_team_iam_role for step in start_processing_step_ids}
    if None in owners:
        not_owned = sorted(str(step) for step in start_processing_step_ids if step.l2_team_iam_role is None)
        raise ValueError(f"You are not allowed to run {', '.join(not_owned)}: your team does not own them.")
    if len(owners) > 1:
        by_owner = {
            owner: sorted(str(step) for step in start_processing_step_ids if step.l2_team_iam_role == owner)
            for owner in owners
        }
        raise ValueError(
            f"A request can run only one team's steps; these belong to {by_owner}. Please send one request per team."
        )
    return owners.pop()


def build_request_detail(
    applicable_dates: list[str | date | datetime],
    start_processing_step_ids: list[str | ProcessingStepIdentifier],
    *,
    requester: str,
    process_downstream: bool = False,
    run_config: RunConfig | None = None,
    campaign_id: str | None = None,
    request_id: ULID | None = None,
) -> dict:
    """Build the ``Detail`` of a manual processing request event.

    Parameters
    ----------
    applicable_dates : list[str | datetime.date | datetime.datetime]
        The dates to process; the SDC starts one run per date.
    start_processing_step_ids : list[str | ProcessingStepIdentifier]
        The nodes to run; at least one.
    requester : str
        The signed-in user's email (for CI, its session name).
    process_downstream : bool, optional
        Also run every node downstream of the start steps. Defaults to False.
    run_config : dict[ProcessingStepIdentifier, NodeVersionPins], optional
        Version pins and ``force``, one entry per node that sets any. None (default) uses the DAG's own versions for
        every node.
    campaign_id : str, optional
        A label put on every run the request starts (one per date), tying the request's runs together. Defaults to
        ``manual-requests-<current UTC time>``.
    request_id : ULID, optional
        The request's id. A new one is made when not given.

    Returns
    -------
    dict
        The event detail, JSON-serializable.

    Raises
    ------
    ValueError
        If there are no dates or no start steps, a date is not a real date, a step id is not valid, or ``run_config``
        sets ``force`` on a node that is not an L1A step.
    """
    if not applicable_dates:
        raise ValueError("A request needs at least one applicable date.")
    if not start_processing_step_ids:
        raise ValueError("A request needs at least one start step.")
    steps = [ProcessingStepIdentifier(step) for step in start_processing_step_ids]
    forced = sorted(
        str(node) for node, settings in (run_config or {}).items() if settings.force and node.level is not DataLevel.L1A
    )
    if forced:
        raise ValueError(f"Only an L1A step takes force; it is set on {', '.join(forced)}.")
    if campaign_id is None:
        campaign_id = f"{DEFAULT_CAMPAIGN_PREFIX}{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    return {
        "request_id": str(request_id or ULID()),
        "requester": requester,
        "campaign_id": campaign_id,
        "applicable_dates": [to_date(d).isoformat() for d in applicable_dates],
        "start_processing_step_ids": [str(step) for step in steps],
        "process_downstream": process_downstream,
        "run_config": (
            {
                str(node): version_pins.model_dump(mode="json", exclude_unset=True)
                for node, version_pins in run_config.items()
            }
            if run_config
            else None
        ),
    }


def send_request(detail: dict, *, source: str, boto_session: boto3.Session) -> None:
    """Put one manual processing request event on the SDC event bus.

    Parameters
    ----------
    detail : dict
        The event detail, from ``build_request_detail``.
    source : str
        The event source: ``processing-request.<team>``, the team lowercased, or ``processing-request.admin``.
    boto_session : boto3.Session
        The session to send with: the team role's, or an admin's own sign-in.

    Raises
    ------
    PermissionError
        If AWS refuses to put the request on the event bus as ``source``, e.g. the role may not send this source.
    RuntimeError
        If EventBridge takes the call but does not accept the entry, e.g. an internal failure.
    botocore.exceptions.ClientError
        If sending fails for any other reason.
    """
    event_bus_name = find_event_bus_in_account_by_partial_name(boto_session, SDC_EVENT_BUS_PARTIAL_NAME)
    try:
        response = boto_session.client("events").put_events(
            Entries=[
                {
                    "Source": source,
                    "DetailType": MANUAL_PROCESSING_EVENT_DETAIL_TYPE,
                    "Detail": json.dumps(detail),
                    "EventBusName": event_bus_name,
                }
            ]
        )
    except ClientError as err:
        # EventBridge refuses a source the role may not send by failing the whole call, not as a failed entry.
        if err.response["Error"]["Code"] != "AccessDeniedException":
            raise
        raise PermissionError(
            f"AWS refused to put the manual processing request on event bus {event_bus_name} as {source}. Check "
            "that you are on the team that owns the start steps and are using the latest libera-utils; if it "
            "persists, contact the SDC team."
        ) from err
    if response.get("FailedEntryCount", 0) > 0:
        errors = "; ".join(
            f"{entry.get('ErrorCode')}: {entry.get('ErrorMessage')}"
            for entry in response["Entries"]
            if "ErrorCode" in entry
        )
        raise RuntimeError(
            f"EventBridge did not accept the manual processing request on event bus {event_bus_name} ({errors}); "
            "nothing was sent. Send it again; if it fails again, contact the SDC team."
        )
    logger.info(f"Put manual processing request {detail['request_id']} ({source}) on event bus {event_bus_name}.")


def _request_log_entries(logs_client: Any, request_id: str) -> list[dict]:
    """Return a request's request log entries so far.

    Parameters
    ----------
    logs_client : Any
        A boto3 CloudWatch Logs client.
    request_id : str
        The request's id, which names its log stream.

    Returns
    -------
    list[dict]
        The entries, oldest first; none when the stream doesn't exist yet.
    """
    try:
        response = logs_client.get_log_events(
            logGroupName=REQUEST_LOG_GROUP_NAME, logStreamName=request_id, startFromHead=True
        )
    except ClientError as err:
        if err.response["Error"]["Code"] == "ResourceNotFoundException":
            return []
        raise
    return [json.loads(event["message"]) for event in response["events"]]


def _archived_product_file(table: Any, product: DataProductIdentifier, day: str, run_id: str) -> str | None:
    """Return the file of a product a run archived for a day, if there is one yet.

    Parameters
    ----------
    table : Any
        The File Metadata table, a boto3 DynamoDB ``Table``.
    product : DataProductIdentifier
        The daily product.
    day : str
        The applicable date, ``YYYY-MM-DD``.
    run_id : str
        The run's id, which its files carry as ``job-id``.

    Returns
    -------
    str | None
        The archived file's name, or None when the run has archived none for that day yet.
    """
    response = table.query(
        IndexName=PRODUCT_SEARCH_INDEX_NAME,
        KeyConditionExpression=Key("product-id").eq(str(product)) & Key("SK").eq(f"{PARTITION_SORT_KEY_PREFIX}{day}"),
    )
    for record in response["Items"]:
        base = table.get_item(Key={"PK": record["PK"], "SK": BASE_RECORD_SORT_KEY}).get("Item") or {}
        if base.get("job-id") == run_id:
            return record["PK"]
    return None


def verify_request(
    request_id: str, *, boto_session: boto3.Session, wait_time: float, check_products: bool = True
) -> dict:
    """Wait for the SDC's answer to a request, then for its runs' archived products, and log what it finds.

    Polls the request's log stream until it holds a ``rejected`` entry or a ``runs`` entry (the run ids, written one
    read after ``accepted``). Then, with ``check_products``, polls File Metadata for each daily product of each node
    in the run, on each day, archived by that day's run, until all are archived. Each poll also reads the stream for
    ``failed`` entries, which the SDC writes when a run fails, any time after ``runs``. A failure Dagster will not
    retry ends the wait for that run's products; a retried one does not, since the retry archives under the first
    run's id. Both stop when ``wait_time`` runs out, so a request whose runs take hours needs a long ``wait_time``, or
    a later look with ``request_status``. With ``runs``, it logs the Dagster UI link of each run and of all the
    request's runs, when the SDC gives them.

    Parameters
    ----------
    request_id : str
        The request's id, which names its log stream.
    boto_session : boto3.Session
        Session used to read the request log and File Metadata.
    wait_time : float
        Maximum seconds to wait, for the answer and the products together.
    check_products : bool, optional
        Whether to look for the archived products once the runs have started. Defaults to True.

    Returns
    -------
    dict
        ``entries``: the request's log entries so far; ``archived``: ``{day: {product id: file name}}`` for the
        products found; ``missing``: ``{day: [product id, ...]}`` for those not archived yet; ``failed``: the
        ``failed`` entries of runs Dagster retried. Empty entries mean the SDC hasn't answered yet, which is logged
        as a warning.

    Raises
    ------
    ValueError
        If the SDC rejected the request, or once the wait ends, if any of its runs failed and will not be retried (a
        ``failed`` entry without ``will_retry`` counts as final); the message gives each reason.
    botocore.exceptions.ClientError
        If the request log can't be read for any reason other than the stream not existing yet, e.g. access denied.
    """
    logs_client = boto_session.client("logs")
    deadline = time.monotonic() + wait_time
    while True:
        entries = _request_log_entries(logs_client, request_id)
        statuses = {entry.get("status") for entry in entries}
        if RequestLogStatus.REJECTED in statuses or RequestLogStatus.RUNS in statuses or time.monotonic() >= deadline:
            break
        time.sleep(VERIFY_POLL_INTERVAL_SECONDS)

    result: dict = {"entries": entries, "archived": {}, "missing": {}, "failed": []}
    accepted = next((entry for entry in entries if entry.get("status") == RequestLogStatus.ACCEPTED), None)
    runs = next((entry for entry in entries if entry.get("status") == RequestLogStatus.RUNS), None)
    for entry in entries:
        if entry.get("status") == RequestLogStatus.REJECTED:
            raise ValueError(f"The SDC rejected request {request_id}: {entry.get('reason')}")
    if accepted:
        logger.info(
            f"The SDC accepted request {request_id}: nodes {accepted.get('nodes')} on dates {accepted.get('dates')}."
        )
    if runs:
        for run in runs.get("runs", []):
            link = f" ({run['ui']})" if run.get("ui") else ""
            logger.info(f"Request {request_id} started run {run['run_id']} for {run['date']}{link}.")
        if runs.get("ui"):
            logger.info(f"All runs of request {request_id}: {runs['ui']}")

    if not entries:
        logger.warning(
            f"No answer to request {request_id} within {wait_time} seconds. The SDC may still be reading it; look up "
            f"request {request_id} again later."
        )
        return result
    if not runs:
        logger.warning(
            f"Request {request_id} was accepted, but its runs had not started within {wait_time} seconds. Look up "
            f"request {request_id} again later."
        )
        return result
    if not check_products or not accepted:
        return result

    # Products on other partitions (e.g. version-partitioned) are not archived under a day, so they are not checked.
    products = [product for node in accepted.get("nodes", []) for product in ProcessingStepIdentifier(node).products]
    daily = [product for product in products if product.partition_scheme == PartitionScheme.DAILY]
    others = sorted({str(product) for product in products if product not in daily})
    if others:
        logger.info(f"Not checked, not daily products: {', '.join(others)}.")
    table = boto_session.resource("dynamodb").Table(
        find_dynamodb_table_in_account_by_partial_name(boto_session, FILE_METADATA_TABLE_PARTIAL_NAME)
    )
    pending = {(run["date"], run["run_id"], product) for run in runs.get("runs", []) for product in daily}
    while True:
        # A run's failure is written to its stream any time after the runs entry, so each poll reads it again.
        failed = [
            entry
            for entry in _request_log_entries(logs_client, request_id)
            if entry.get("status") == RequestLogStatus.FAILED
        ]
        retried = [entry for entry in failed if entry.get("will_retry") is True]
        final = [entry for entry in failed if entry.get("will_retry") is not True]
        for day, run_id, product in sorted(pending):
            name = _archived_product_file(table, product, day, run_id)
            if name:
                result["archived"].setdefault(day, {})[str(product)] = name
                pending.discard((day, run_id, product))
        # A run that failed for good has ended, so whatever it archived was found above; the rest will never come. A
        # retry archives under its first run's id (root_run_id), which the runs entry lists.
        ended_run_ids = {entry.get("root_run_id") or entry.get("run_id") for entry in final}
        pending = {item for item in pending if item[1] not in ended_run_ids}
        if not pending or time.monotonic() >= deadline:
            break
        time.sleep(VERIFY_POLL_INTERVAL_SECONDS)

    result["failed"] = retried
    for entry in retried:
        link = f" ({entry['ui']})" if entry.get("ui") else ""
        logger.warning(
            f"Request {request_id}: the run for {entry.get('date')} failed and Dagster retried it: "
            f"{entry.get('reason')}{link}."
        )
    for day, products in sorted(result["archived"].items()):
        for product, name in sorted(products.items()):
            logger.info(f"Request {request_id}: {product} for {day} is archived: {name}.")
    for day, _, product in sorted(pending):
        result["missing"].setdefault(day, []).append(str(product))
    if result["missing"]:
        logger.warning(
            f"Request {request_id}: not archived yet: "
            + "; ".join(f"{day}: {', '.join(products)}" for day, products in sorted(result["missing"].items()))
            + f". A run can take hours; look up request {request_id} again later."
        )
    if final:
        raise ValueError(
            f"Request {request_id}: "
            + "; ".join(f"the run for {entry.get('date')} failed: {entry.get('reason')}" for entry in final)
            + ". Fix the cause and send the request again for those dates, or ask the SDC team if the reason is "
            "unclear."
        )
    return result


def request_status(request_id: str, *, profile_name: str | None = None, wait_time: float = 0) -> dict:
    """Look up a request's status: the SDC's answer, its runs and their failures, and the products archived so far.

    The same lookup as ``--verify``, made any time after the request was sent. An admin sign-in reads with its own
    session; an L2 developer sign-in, which can read nothing itself, reads through the generic ``LiberaUtils`` role.

    Parameters
    ----------
    request_id : str
        The request's id, as the CLI printed it when it sent the request.
    profile_name : str, optional
        AWS profile of the caller's own SSO sign-in.
    wait_time : float, optional
        Maximum seconds to wait for anything still missing. Defaults to 0: look once.

    Returns
    -------
    dict
        As ``verify_request`` returns it.

    Raises
    ------
    ValueError
        If the request id is not a ULID, the sign-in is not through a role, the SDC rejected the request, or any of
        its runs failed and will not be retried.
    botocore.exceptions.ClientError
        If the request log can't be read for any reason other than the stream not existing yet, e.g. access denied.
    """
    request_id = str(ULID.from_str(request_id))
    base_session = boto3.Session(profile_name=profile_name)
    if is_admin_login(base_session.client("sts").get_caller_identity()["Arn"]):
        session = base_session
    else:
        session = get_l2_team_role_session(profile_name=profile_name)
    return verify_request(request_id, boto_session=session, wait_time=wait_time)


def start_manual_processing(
    applicable_dates: list[str | date | datetime],
    start_processing_step_ids: list[str | ProcessingStepIdentifier],
    *,
    profile_name: str | None = None,
    process_downstream: bool = False,
    run_config: RunConfig | None = None,
    campaign_id: str | None = None,
    allow_admin: bool = True,
    verify: bool = False,
    wait_time: float = DEFAULT_VERIFY_WAIT_SECONDS,
    confirm: Callable[[dict, str], bool] | None = None,
) -> ULID | None:
    """Send a manual processing request to the SDC, as an admin or as the L2 team that owns the start steps.

    The caller's login decides (see ``is_admin_login``): an admin login sends the admin source with that login, for
    any start steps; an L2 developer login assumes the role of the team that owns every start step and sends the
    team's source. The request id names the request in the SDC's monitoring tools, where its status and its runs can be
    looked up.

    Parameters
    ----------
    applicable_dates : list[str | datetime.date | datetime.datetime]
        The dates to process; the SDC starts one run per date.
    start_processing_step_ids : list[str | ProcessingStepIdentifier]
        The nodes to run; at least one. For an L2 developer, all owned by one L2 team.
    profile_name : str, optional
        AWS profile of the caller's own SSO login. None uses standard boto resolution.
    process_downstream : bool, optional
        Also run every node downstream of the start steps. Defaults to False.
    run_config : dict[ProcessingStepIdentifier, NodeVersionPins], optional
        Version pins and ``force``, one entry per node that sets any.
    campaign_id : str, optional
        A label put on every run the request starts (one per date), tying the request's runs together. Defaults to
        ``manual-requests-<current UTC time>``.
    allow_admin : bool, optional
        Whether an admin login may send the request. Defaults to True.
    verify : bool, optional
        Wait for the SDC's answer, then its runs' archived products (see ``verify_request``). Defaults to False.
    wait_time : float, optional
        Maximum seconds to wait when verifying, for the answer and the products together, by default 120.
    confirm : collections.abc.Callable[[dict, str], bool], optional
        Called with the event detail and source once every check has passed, just before sending; the request is
        sent only if it returns True. None (default) sends without asking.

    Returns
    -------
    ULID | None
        The request's id, or None when ``confirm`` declined and nothing was sent.

    Raises
    ------
    ValueError
        If the sign-in is not through a role, the request is not valid (no dates, a date that is not real, no start
        steps, an L2 developer's steps not all of one L2 team, an admin login when ``allow_admin`` is False), the L2
        developer is not on the steps' team, or, with ``verify``, the SDC rejected it or one of its runs failed and
        will not be retried.
    PermissionError
        If AWS refuses to put the request on the event bus as its source, e.g. the sign-in may not send this source.
        The message names the signed-in role and what to do next.
    RuntimeError
        If EventBridge does not accept the request for another reason.
    botocore.exceptions.ClientError
        If sending the request fails for a reason other than a refusal, or, with ``verify``, if the request log can't
        be read for any reason other than the stream not existing yet, e.g. access denied.
    """
    base_session = boto3.Session(profile_name=profile_name)
    identity_arn = base_session.client("sts").get_caller_identity()["Arn"]
    # The session name: the user's email for an SSO sign-in, CI's session name for CI. A record of who asked, not a
    # check.
    requester = identity_arn.rsplit("/", 1)[-1]
    request_id = ULID()
    # build_request_detail checks the dates and start steps, so the steps are read back from it.
    detail = build_request_detail(
        applicable_dates,
        start_processing_step_ids,
        requester=requester,
        process_downstream=process_downstream,
        run_config=run_config,
        campaign_id=campaign_id,
        request_id=request_id,
    )
    logger.debug(f"Manual processing request detail: {detail}")
    steps = [ProcessingStepIdentifier(step) for step in detail["start_processing_step_ids"]]
    if is_admin_login(identity_arn):
        if not allow_admin:
            raise ValueError(
                "This request does not allow an admin login, and you are signed in with one. Please sign in with "
                "your L2 developer AWS SSO login."
            )
        team = ADMIN_TEAM
    else:
        team = get_team_for_steps(steps)

    if team == ADMIN_TEAM:
        session = base_session
    else:
        # The team role's trust policy lists the team's members, so AWS refuses anyone else here.
        try:
            session = get_l2_team_role_session(profile_name=profile_name, role_name=f"{L2_DEVELOPER_ROLE_PATH}/{team}")
        except ValueError as err:
            raise ValueError(
                f"You are not allowed to run {', '.join(map(str, steps))}: they belong to {team}, and {requester} "
                f"could not sign in to {team}'s role. Please check that you are a member of {team}."
            ) from err
    source = f"{PROCESSING_REQUEST_SOURCE_PREFIX}{team.lower()}"
    if confirm is not None and not confirm(detail, source):
        logger.info(f"Not sent: request {request_id} was not confirmed.")
        return None
    try:
        send_request(detail, source=source, boto_session=session)
    except PermissionError as err:
        role = get_login_role(identity_arn)
        refused = f"AWS refused to send request {request_id} as {source} from your sign-in role {role}"
        if team == ADMIN_TEAM:
            next_step = (
                "If you are an SDC developer, sign in with your SDC developer (admin) AWS SSO login and pass its "
                "profile with --profile; if you are an L2 developer, sign in with your L2 developer AWS SSO login."
            )
        else:
            # The team's role was assumed above, so the user is on the team.
            next_step = f"You signed in to {team}'s role; check that you are using the latest libera-utils."
        raise PermissionError(f"{refused}. {next_step} If it persists, contact the SDC team.") from err

    logger.info(
        f"Sent request {request_id} for {detail['start_processing_step_ids']} on {len(detail['applicable_dates'])} "
        f"date(s), campaign {detail['campaign_id']}. Use request id {request_id} to look up the status of this "
        "request and its runs in the SDC's monitoring tools."
    )

    if verify:
        verify_request(str(request_id), boto_session=session, wait_time=wait_time)
    return request_id


def step_function_trigger(
    algorithm_name: str | ProcessingStepIdentifier,
    applicable_day: str | date | datetime,
    *,
    profile_name: str | None = None,
    verify: bool = False,
    wait_time: float = DEFAULT_VERIFY_WAIT_SECONDS,
    confirm: Callable[[dict, str], bool] | None = None,
) -> ULID | None:
    """Request one node for one date, without its downstream nodes.

    ``start_manual_processing`` restricted to one step, one date, never downstream, no run config or campaign: it calls
    ``start_manual_processing(..., process_downstream=False)`` and sends the same request. An admin login sends it as
    admin for any step; an L2 developer login sends it as the team that owns the step.

    Parameters
    ----------
    algorithm_name : str or ProcessingStepIdentifier
        The processing step to run.
    applicable_day : str | datetime.date | datetime.datetime
        The day of data to process.
    profile_name : str, optional
        AWS profile of the caller's own SSO login.
    verify : bool, optional
        Wait for the SDC's answer in the request log. Defaults to False.
    wait_time : float, optional
        Maximum seconds to wait when verifying, by default 120.
    confirm : collections.abc.Callable[[dict, str], bool], optional
        As ``start_manual_processing`` takes it. None (default) sends without asking.

    Returns
    -------
    ULID | None
        The request's id, or None when ``confirm`` declined and nothing was sent.

    Raises
    ------
    ValueError
        If the sign-in is not through a role, the day is not a real date, for an L2 developer no L2 team owns the
        step or the user is not on the step's team, or, with ``verify``, the SDC rejected the request or its run
        failed and will not be retried.
    PermissionError
        If AWS refuses to put the request on the event bus as its source, e.g. the sign-in may not send this source.
        The message names the signed-in role and what to do next.
    RuntimeError
        If EventBridge does not accept the request for another reason.
    botocore.exceptions.ClientError
        If sending the request fails for a reason other than a refusal, or, with ``verify``, if the request log can't
        be read for any reason other than the stream not existing yet, e.g. access denied.
    """
    return start_manual_processing(
        [applicable_day],
        [algorithm_name],
        profile_name=profile_name,
        process_downstream=False,
        verify=verify,
        wait_time=wait_time,
        confirm=confirm,
    )


def _ask_before_sending(detail: dict, source: str) -> bool:
    """Show the whole request and ask whether to send it: the CLI's ``confirm`` for ``start_manual_processing``.

    Parameters
    ----------
    detail : dict
        The event detail, from ``build_request_detail``.
    source : str
        The event source the request is sent with.

    Returns
    -------
    bool
        True if the user answered ``y`` or ``yes``; anything else cancels.

    Raises
    ------
    ValueError
        If there is no input to read an answer from (e.g. a script or CI job), which must pass ``-y``.
    """
    dates = sorted(detail["applicable_dates"])
    contiguous = len(dates) > 2 and dates == [day.isoformat() for day in expand_date_range(dates[0], dates[-1])]
    shown_dates = f"{dates[0]} through {dates[-1]}" if contiguous else ", ".join(dates)
    run_config = json.dumps(detail["run_config"]) if detail["run_config"] else "none (the processing DAG's versions)"
    prompt = (
        "You are about to send this manual processing request:\n"
        f"  sent as:          {source}\n"
        f"  requester:        {detail['requester']}\n"
        f"  request id:       {detail['request_id']}\n"
        f"  campaign:         {detail['campaign_id']}\n"
        f"  dates:            {shown_dates} ({len(dates)} in all)\n"
        f"  start steps:      {', '.join(detail['start_processing_step_ids'])}\n"
        f"  downstream steps: {'run' if detail['process_downstream'] else 'not run'}\n"
        f"  run config:       {run_config}\n"
        "The SDC starts one run per date. Type 'y' or 'yes' to send it; anything else cancels: "
    )
    try:
        answer = input(prompt)
    except EOFError as err:
        raise ValueError("No answer to the confirmation prompt; pass -y to send without asking.") from err
    return answer.strip().lower() in ("y", "yes")


def _look_up_status(parsed_args: argparse.Namespace, request_options: dict[str, Any]) -> None:
    """Handle ``--status``: look up a request sent earlier (``request_status``) instead of sending one.

    Parameters
    ----------
    parsed_args : argparse.Namespace
        The parsed CLI arguments, with ``status``, ``wait_time`` and ``profile``.
    request_options : dict[str, Any]
        The command's options for sending a request, by their CLI names, with their values; any one given is an error.

    Raises
    ------
    ValueError
        If a request option was given with ``--status``.
    """
    given = [option for option, value in request_options.items() if value]
    if given:
        raise ValueError(f"--status looks up a request and takes only --wait-time and --profile, not {given}.")
    request_status(
        parsed_args.status,
        profile_name=parsed_args.profile,
        wait_time=parsed_args.wait_time if parsed_args.wait_time is not None else 0,
    )


def step_function_trigger_cli_handler(parsed_args: argparse.Namespace) -> None:
    """CLI handler function for the ``step-function-trigger`` subcommand.

    With ``--status``, looks up a request sent earlier; otherwise shows the request for the step and day, asks for
    confirmation unless ``-y``, and sends it.

    Parameters
    ----------
    parsed_args : argparse.Namespace
        The parsed object of CLI arguments.

    Raises
    ------
    ValueError
        If the step or the day is missing when sending, a request option is given with ``--status``, there is no
        input to read a confirmation from and ``-y`` was not given, or ``step_function_trigger`` or
        ``request_status`` raises it.
    """
    now = datetime.now(UTC)
    configure_task_logging(
        f"step_function_trigger_{now}", limit_debug_loggers="libera_utils", console_log_level=logging.DEBUG
    )
    logger.debug(f"CLI args: {parsed_args}")

    if parsed_args.status:
        _look_up_status(
            parsed_args,
            {
                "algorithm_name": parsed_args.algorithm_name,
                "applicable_day": parsed_args.applicable_day,
                "-y": parsed_args.yes,
                "--verify": parsed_args.verify,
            },
        )
        return
    if not (parsed_args.algorithm_name and parsed_args.applicable_day):
        raise ValueError("algorithm_name and applicable_day are required to send a request.")

    step_function_trigger(
        parsed_args.algorithm_name,
        parsed_args.applicable_day,
        profile_name=parsed_args.profile,
        verify=parsed_args.verify,
        wait_time=parsed_args.wait_time if parsed_args.wait_time is not None else DEFAULT_VERIFY_WAIT_SECONDS,
        confirm=None if parsed_args.yes else _ask_before_sending,
    )


def manual_processing_cli_handler(parsed_args: argparse.Namespace) -> None:
    """CLI handler function for the ``manual-processing`` subcommand.

    With ``--status``, looks up a request sent earlier (``request_status``). Otherwise builds the date list from
    ``--applicable-dates`` or ``--start-date``/``--end-date``, shows the whole request and asks for confirmation
    unless ``-y``, and sends it.

    Parameters
    ----------
    parsed_args : argparse.Namespace
        The parsed object of CLI arguments.

    Raises
    ------
    ValueError
        If ``--start-steps`` is missing when sending, both ``--applicable-dates`` and ``--start-date``/``--end-date``
        are given, neither a date list nor a complete range is given, a date or ``--run-config`` is not valid, a
        request option is given with ``--status``, there is no input to read a confirmation from and ``-y`` was
        not given, or ``start_manual_processing`` or ``request_status`` raises it.
    """
    now = datetime.now(UTC)
    configure_task_logging(
        f"manual_processing_{now}", limit_debug_loggers="libera_utils", console_log_level=logging.DEBUG
    )
    logger.debug(f"CLI args: {parsed_args}")

    if parsed_args.status:
        _look_up_status(
            parsed_args,
            {
                "--applicable-dates": parsed_args.applicable_dates,
                "--start-date": parsed_args.start_date,
                "--end-date": parsed_args.end_date,
                "--start-steps": parsed_args.start_steps,
                "--process-downstream": parsed_args.process_downstream,
                "--run-config": parsed_args.run_config,
                "--campaign": parsed_args.campaign,
                "-y": parsed_args.yes,
                "--verify": parsed_args.verify,
            },
        )
        return

    if not parsed_args.start_steps:
        raise ValueError("--start-steps is required to send a request.")
    if parsed_args.applicable_dates and (parsed_args.start_date or parsed_args.end_date):
        raise ValueError("Only one of --applicable-dates or --start-date/--end-date is allowed.")
    if parsed_args.applicable_dates:
        applicable_dates = parsed_args.applicable_dates
    elif parsed_args.start_date and parsed_args.end_date:
        applicable_dates = expand_date_range(parsed_args.start_date, parsed_args.end_date)
    else:
        raise ValueError("Give --applicable-dates, or both --start-date and --end-date.")

    run_config = parse_run_config(parsed_args.run_config) if parsed_args.run_config else None

    start_manual_processing(
        applicable_dates,
        parsed_args.start_steps,
        profile_name=parsed_args.profile,
        process_downstream=parsed_args.process_downstream,
        run_config=run_config,
        campaign_id=parsed_args.campaign,
        verify=parsed_args.verify,
        wait_time=parsed_args.wait_time if parsed_args.wait_time is not None else DEFAULT_VERIFY_WAIT_SECONDS,
        confirm=None if parsed_args.yes else _ask_before_sending,
    )
