"""Helper functions for AWS access"""

import logging
import re

import boto3
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)

# Partial name used to uniquely identify the SDC central EventBridge bus by regex search (see find_*_by_partial_name).
# Both the manual ingest (s3-utils put) and manual processing flows emit events to this single bus.
SDC_EVENT_BUS_PARTIAL_NAME = "LiberaSDCEventBus"

# The error codes AWS gives a call it refuses: AccessDenied from S3 and STS, AccessDeniedException from the JSON APIs
# (EventBridge, CloudWatch Logs, ECR, DynamoDB).
_ACCESS_DENIED_ERROR_CODES = ("AccessDenied", "AccessDeniedException")


def _session_region(boto_session: boto3.Session) -> str:
    """Return the AWS region configured for the session, raising a clear error if none is set.

    Region is intentionally taken from the user's AWS configuration (profile, ``AWS_REGION``/``AWS_DEFAULT_REGION``,
    or instance metadata) rather than hard-coded, so it follows the caller's environment. A session with no region
    resolved cannot address regional resources (ECR, EventBridge, Batch), so this raises rather than silently
    guessing one.

    Parameters
    ----------
    boto_session : boto3.Session
        The session whose region should be used.

    Returns
    -------
    str
        The resolved AWS region name (e.g. ``"us-west-2"``).

    Raises
    ------
    ValueError
        If the session has no region configured.
    """
    region = boto_session.region_name
    if not region:
        raise ValueError(
            "No AWS region is configured. Set a region in your AWS profile, or via the AWS_REGION / "
            "AWS_DEFAULT_REGION environment variable, and re-run."
        )
    return region


def _single_match_by_partial_name(partial_name: str, names: list[str], *, resource_description: str) -> str:
    """Return the single name matching partial_name, raising if zero or more than one match is found.

    Parameters
    ----------
    partial_name : str
        Literal substring to search for within each candidate name. Regex metacharacters are escaped, so the match
        is a plain substring match (not a regex).
    names : list of str
        Candidate names to search.
    resource_description : str
        Human-readable singular description of the resource (e.g. "bucket"), used in the error message.

    Returns
    -------
    str
        The single matching name.
    """
    name_pattern = re.compile(re.escape(partial_name))
    matches = [name for name in names if name_pattern.search(name)]
    if len(matches) != 1:
        raise ValueError(
            f"Error finding a single {resource_description} matching name {partial_name}. "
            f"Found {len(matches)} matches: {matches}"
        )
    return matches.pop()


def find_bucket_in_account_by_partial_name(boto_session: boto3.Session, partial_name: str) -> str:
    """Finds a bucket by substring match to the bucket name. Raises if zero or more than one bucket matches."""
    s3 = boto_session.client("s3")
    response = s3.list_buckets()
    return _single_match_by_partial_name(
        partial_name, [b["Name"] for b in response["Buckets"]], resource_description="bucket"
    )


def find_event_bus_in_account_by_partial_name(boto_session: boto3.Session, partial_name: str) -> str:
    """Finds an EventBridge event bus by substring match to its name. Raises if zero or more than one bus matches."""
    events = boto_session.client("events")
    response = events.list_event_buses()
    return _single_match_by_partial_name(
        partial_name, [bus["Name"] for bus in response["EventBuses"]], resource_description="event bus"
    )


def find_dynamodb_table_in_account_by_partial_name(boto_session: boto3.Session, partial_name: str) -> str:
    """Finds a DynamoDB table by substring match to its name. Raises if zero or more than one table matches."""
    dynamodb = boto_session.client("dynamodb")
    table_names: list[str] = []
    paginator = dynamodb.get_paginator("list_tables")
    for page in paginator.paginate():
        table_names.extend(page["TableNames"])
    return _single_match_by_partial_name(partial_name, table_names, resource_description="DynamoDB table")


def get_login_role(identity_arn: str) -> str:
    """Return the role a user signed in with, from their caller identity ARN: the name a request is sent as.

    Parameters
    ----------
    identity_arn : str
        The caller identity ARN of the sign-in, e.g.
        ``arn:aws:sts::<account>:assumed-role/AWSReservedSSO_AWSAdministratorAccess_b26f.../<email>``.

    Returns
    -------
    str
        The role's name as the ARN gives it, case and SSO suffix kept and without its IAM path, e.g.
        ``AWSReservedSSO_AWSAdministratorAccess_b26f...`` or ``L2-Unfiltering``.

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


def _access_denied_error(error: BaseException) -> ClientError | None:
    """Return the AWS refusal behind an error, if there is one.

    A refusal is a ``botocore.exceptions.ClientError`` whose code is in ``_ACCESS_DENIED_ERROR_CODES``. It may be the
    error itself, or what an error was raised from or while handling, as boto3's S3 transfer raises
    ``S3UploadFailedError`` while handling the refused ``PutObject``.

    Parameters
    ----------
    error : BaseException
        The error a command raised.

    Returns
    -------
    botocore.exceptions.ClientError | None
        The refusal, or None if AWS refused nothing.
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, ClientError) and error.response.get("Error", {}).get("Code") in _ACCESS_DENIED_ERROR_CODES:
            return error
        error = error.__cause__ or error.__context__
    return None


def _refusal_message(refusal: ClientError, profile_name: str | None) -> str:
    """Return the message the CLI exits with when AWS refuses a call.

    The message says what was refused, who is signed in, and what to do next. The signed-in role is read from the
    sign-in's caller identity, which every sign-in may read. When the refusal is the profile's own role being assumed
    (botocore's ``AssumeRole`` for a ``source_profile`` plus ``role_arn`` profile), or that read fails too, the message
    names the profile instead. A sign-in that is not through a role, such as an IAM user, is told to sign in with a
    role.

    Parameters
    ----------
    refusal : botocore.exceptions.ClientError
        The refused call.
    profile_name : str | None
        The ``--profile`` given, or None for the default profile.

    Returns
    -------
    str
        The message.
    """
    profile = f"profile {profile_name}" if profile_name else "the default profile"
    reason = refusal.response.get("Error", {}).get("Message")
    refused = f"AWS refused {refusal.operation_name}: {reason}" if reason else f"AWS refused {refusal.operation_name}"
    arn = None
    if refusal.operation_name != "AssumeRole":
        try:
            arn = boto3.Session(profile_name=profile_name).client("sts").get_caller_identity()["Arn"]
        except (ClientError, BotoCoreError):
            pass
    if arn is None:
        return (
            f"{refused}. AWS could not sign you in with {profile}. Check that the profile's role_arn names your L2 "
            "team's role; if it does, ask the SDC team to add you to that team's allow list. Otherwise pass the "
            "profile you sign in with using --profile."
        )
    try:
        role = get_login_role(arn)
    except ValueError:
        return (
            f"{refused}. You are signed in as {arn} ({profile}), which is not a role. Sign in with your L2 team-role "
            "profile or your SDC developer profile and pass it with --profile."
        )
    return (
        f"{refused}. You are signed in as {role} ({profile}), which may not do this. An L2 developer signs in with "
        "their team-role profile, passed with --profile, and works only on their team's processing steps; an SDC "
        "developer signs in with their own profile. If it persists, contact the SDC team."
    )
