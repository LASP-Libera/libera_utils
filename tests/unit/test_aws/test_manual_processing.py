"""Tests for the manual_processing module (manual processing requests via the SDC event bus)."""

import argparse
import json
import logging
import time
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import boto3
import pytest
from botocore.exceptions import ClientError
from ulid import ULID

from libera_utils.aws import manual_processing as mp
from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier

REQUESTER = "someone@lasp.colorado.edu"
ADMINISTRATOR_ACCESS_LOGIN = (
    f"arn:aws:sts::123456789012:assumed-role/AWSReservedSSO_AWSAdministratorAccess_b26fd0fad449c29d/{REQUESTER}"
)
CI_LOGIN = "arn:aws:sts::123456789012:assumed-role/GitHubActions-LiberaSDC-dev/GitHubActions"
POWER_USER_LOGIN = (
    f"arn:aws:sts::123456789012:assumed-role/AWSReservedSSO_Project-Power-User_841e3eabbe0bb98f/{REQUESTER}"
)
PROJECT_ADMIN_LOGIN = (
    f"arn:aws:sts::123456789012:assumed-role/AWSReservedSSO_Project-Admin_896b7e8a71238431/{REQUESTER}"
)
# An L2 developer's team-role profile (source_profile plus role_arn), with botocore's default session name.
TEAM_ROLE_LOGIN = "arn:aws:sts::123456789012:assumed-role/L2-Unfiltering/botocore-session-1700000000"


@pytest.fixture
def login():
    """Return a function that signs in with the given caller identity ARN.

    It returns the sign-in: ``session_class``, the patched ``boto3.Session``, and ``session``, the session it makes.
    """
    with patch("libera_utils.aws.manual_processing.boto3.Session") as mock_session_class:

        def _login(identity_arn: str):
            session = mock_session_class.return_value
            session.client.return_value.get_caller_identity.return_value = {"Arn": identity_arn}
            return SimpleNamespace(session_class=mock_session_class, session=session)

        yield _login


@pytest.fixture
def session_with_put_events(make_sdc_event_bus):
    """Return a function that makes a session on the SDC event bus whose ``put_events`` is the given function."""

    def _session(put_events):
        session = boto3.Session(profile_name="test-profile")
        real_client = session.client

        def client(service_name, *args, **kwargs):
            made = real_client(service_name, *args, **kwargs)
            if service_name == "events":
                made.put_events = put_events
            return made

        session.client = client
        return session

    return _session


@pytest.fixture
def write_request_log(mock_s3_context_with_profile, monkeypatch):
    """Create the request log group and return a function that appends an entry to a request's stream.

    Verification polls without sleeping, so a test that waits only waits ``wait_time``.
    """
    monkeypatch.setattr(mp, "VERIFY_POLL_INTERVAL_SECONDS", 0)
    logs = boto3.Session(profile_name="test-profile").client("logs")
    logs.create_log_group(logGroupName=mp.REQUEST_LOG_GROUP_NAME)

    def _write(request_id: str, entry: dict) -> None:
        streams = logs.describe_log_streams(logGroupName=mp.REQUEST_LOG_GROUP_NAME, logStreamNamePrefix=request_id)
        if not streams["logStreams"]:
            logs.create_log_stream(logGroupName=mp.REQUEST_LOG_GROUP_NAME, logStreamName=request_id)
        logs.put_log_events(
            logGroupName=mp.REQUEST_LOG_GROUP_NAME,
            logStreamName=request_id,
            logEvents=[{"timestamp": int(datetime.now().timestamp() * 1000), "message": json.dumps(entry)}],
        )

    return _write


@pytest.fixture
def archive_product(mock_s3_context_with_profile):
    """Create a File Metadata table with its product search index, and return a function that records an archived
    file of a product on a day, made by a run (its base record and its partition record)."""
    session = boto3.Session(profile_name="test-profile")
    client = session.client("dynamodb")
    table_name = "SDC-DynamoDbMetadataFileMetadataTableTest"
    client.create_table(
        TableName=table_name,
        KeySchema=[{"AttributeName": "PK", "KeyType": "HASH"}, {"AttributeName": "SK", "KeyType": "RANGE"}],
        AttributeDefinitions=[
            {"AttributeName": "PK", "AttributeType": "S"},
            {"AttributeName": "SK", "AttributeType": "S"},
            {"AttributeName": "product-id", "AttributeType": "S"},
        ],
        GlobalSecondaryIndexes=[
            {
                "IndexName": mp.PRODUCT_SEARCH_INDEX_NAME,
                "KeySchema": [
                    {"AttributeName": "product-id", "KeyType": "HASH"},
                    {"AttributeName": "SK", "KeyType": "RANGE"},
                ],
                "Projection": {"ProjectionType": "ALL"},
            }
        ],
        BillingMode="PAY_PER_REQUEST",
    )
    table = session.resource("dynamodb").Table(table_name)

    def _archive(product: str, day: str, run_id: str, filename: str) -> None:
        table.put_item(Item={"PK": filename, "SK": "#", "product-id": product, "job-id": run_id})
        table.put_item(Item={"PK": filename, "SK": f"PARTITION#{day}", "product-id": product})

    return _archive


class TestBuildRequestDetail:
    """The event detail the SDC's manual request sensor reads."""

    def test_one_node_one_date(self):
        request_id = ULID()
        detail = mp.build_request_detail(
            ["2026-11-23"],
            ["l1b-cam"],
            requester=REQUESTER,
            campaign_id="l1b-cam-november-reprocess",
            request_id=request_id,
        )
        assert detail == {
            "request_id": str(request_id),
            "requester": REQUESTER,
            "campaign_id": "l1b-cam-november-reprocess",
            "applicable_dates": ["2026-11-23"],
            "start_processing_step_ids": ["l1b-cam"],
            "process_downstream": False,
            "run_config": None,
        }

    def test_dates_and_steps_are_normalized(self):
        detail = mp.build_request_detail(
            [date(2026, 11, 1), datetime(2026, 11, 5, 12), "2026-11-12"],
            [ProcessingStepIdentifier.l1b_rad, "l1b-cam"],
            requester=REQUESTER,
        )
        assert detail["applicable_dates"] == ["2026-11-01", "2026-11-05", "2026-11-12"]
        assert detail["start_processing_step_ids"] == ["l1b-rad", "l1b-cam"]

    def test_downstream_is_sent_when_asked(self):
        detail = mp.build_request_detail(["2026-11-22"], ["l1b-cam"], requester=REQUESTER, process_downstream=True)
        assert detail["process_downstream"] is True

    def test_run_config_is_sent_as_given(self):
        run_config = mp.parse_run_config(
            '{"l1b-rad": {"algorithm_version": "==3.1.0"},'
            ' "l2-cf-cam": {"input_version_specs": {"RAD-4CH": "==3.1.0", "CAM": ["2.0.1"]}}}'
        )
        detail = mp.build_request_detail(["2026-11-22"], ["l1b-rad"], requester=REQUESTER, run_config=run_config)
        assert detail["run_config"] == {
            "l1b-rad": {"algorithm_version": "==3.1.0"},
            "l2-cf-cam": {"input_version_specs": {"RAD-4CH": "==3.1.0", "CAM": ["2.0.1"]}},
        }

    def test_force_on_a_step_that_is_not_l1a_raises(self):
        """Only an L1A step takes force, so it is refused on any other step before anything is sent."""
        run_config = mp.parse_run_config('{"l1b-cam": {"force": true}}')
        with pytest.raises(ValueError, match="Only an L1A step takes force; it is set on l1b-cam"):
            mp.build_request_detail(["2026-11-22"], ["l1b-cam"], requester=REQUESTER, run_config=run_config)

    def test_default_campaign_id_names_the_current_time(self):
        with patch("libera_utils.aws.manual_processing.datetime") as mock_datetime:
            mock_datetime.now.return_value = datetime(2026, 12, 1, 14, 3, 22)
            detail = mp.build_request_detail([date(2026, 11, 22)], ["l1b-cam"], requester=REQUESTER)
        assert detail["campaign_id"] == "manual-requests-20261201T140322Z"

    def test_each_request_gets_its_own_id(self):
        first = mp.build_request_detail(["2026-11-22"], ["l1b-cam"], requester=REQUESTER)
        second = mp.build_request_detail(["2026-11-22"], ["l1b-cam"], requester=REQUESTER)
        assert first["request_id"] != second["request_id"]
        ULID.from_str(first["request_id"])

    @pytest.mark.parametrize(
        ("dates", "steps", "match"),
        [
            (["2026-11-22"], [], "at least one start step"),
            ([], ["l1b-cam"], "at least one applicable date"),
            (["2026-11-22"], ["not-a-step"], "not-a-step"),
            (["2026-02-30"], ["l1b-cam"], "'2026-02-30' is not a real date"),
            (["2026-11-xx"], ["l1b-cam"], "'2026-11-xx' is not a real date"),
        ],
    )
    def test_invalid_request_raises(self, dates, steps, match):
        with pytest.raises(ValueError, match=match):
            mp.build_request_detail(dates, steps, requester=REQUESTER)


class TestParseRunConfig:
    """``--run-config`` checks what it can without the DAG: ids are valid and version specs parse."""

    def test_json_text(self):
        run_config = mp.parse_run_config('{"l2-unf-rad-cam": {"algorithm_version": "==1.2.0"}}')
        assert list(run_config) == [ProcessingStepIdentifier.l2_unf_rad_cam]
        pins = run_config[ProcessingStepIdentifier.l2_unf_rad_cam]
        assert pins.algorithm_version == "==1.2.0"
        assert pins.input_version_specs == {}

    def test_json_file(self, tmp_path):
        path = tmp_path / "pins.json"
        path.write_text(json.dumps({"l2-toa-flux-cam": {"input_version_specs": {"UNF-RAD-CAM": "==1.2.0"}}}))
        run_config = mp.parse_run_config(str(path))
        pins = run_config[ProcessingStepIdentifier.l2_toa_flux_cam]
        assert pins.algorithm_version is None
        assert pins.input_version_specs == {DataProductIdentifier.l2_unf_rad_cam: "==1.2.0"}

    def test_list_of_versions(self):
        run_config = mp.parse_run_config('{"l1b-cam": {"algorithm_version": ["2.0.1", "2.0.2"]}}')
        assert run_config[ProcessingStepIdentifier.l1b_cam].algorithm_version == ["2.0.1", "2.0.2"]

    @pytest.mark.parametrize(
        ("run_config", "match"),
        [
            ('{"not-a-step": {"algorithm_version": "==1.0.0"}}', "not-a-step"),
            ('{"l2-cf-cam": {"input_version_specs": {"NOT-A-PRODUCT": "==1.0.0"}}}', "NOT-A-PRODUCT"),
            ('{"l2-cf-cam": {"algorithm_version": "not a spec"}}', "not a spec"),
            ('{"l2-cf-cam": {"algorithm_version": ["1.0.0", "not.a.version"]}}', "not.a.version"),
            ('{"l2-cf-cam": {"algorithm-version": "==1.0.0"}}', "algorithm-version"),
            ('{"l1b-cam": {"force": "true"}}', "valid boolean"),
            ('{"l1b-cam": {"force": 1}}', "valid boolean"),
            ('{"l2-cf-cam": ', "EOF"),
        ],
    )
    def test_invalid_run_config_raises(self, run_config, match):
        with pytest.raises(ValueError, match=match):
            mp.parse_run_config(run_config)


class TestExpandDateRange:
    def test_both_ends_are_included(self):
        assert mp.expand_date_range("2026-11-22", "2026-11-24") == [
            date(2026, 11, 22),
            date(2026, 11, 23),
            date(2026, 11, 24),
        ]

    def test_one_day(self):
        assert mp.expand_date_range("2026-11-22", "2026-11-22") == [date(2026, 11, 22)]

    def test_a_date_that_is_not_real_raises(self):
        with pytest.raises(ValueError, match="'2026-11-31' is not a real date"):
            mp.expand_date_range("2026-11-22", "2026-11-31")

    def test_end_before_start_raises(self):
        with pytest.raises(ValueError, match="before start date"):
            mp.expand_date_range("2026-11-23", "2026-11-22")


class TestLogin:
    """A request is sent as the role the user signed in with."""

    def test_get_login_role_is_the_role_before_the_session_name(self):
        assert mp.get_login_role(ADMINISTRATOR_ACCESS_LOGIN) == "AWSReservedSSO_AWSAdministratorAccess_b26fd0fad449c29d"

    def test_get_login_role_of_a_team_role_has_no_path(self):
        assert mp.get_login_role(TEAM_ROLE_LOGIN) == "L2-Unfiltering"

    def test_a_sign_in_that_is_not_a_role_raises(self):
        with pytest.raises(ValueError, match="which is not a role sign-in .*--profile"):
            mp.get_login_role("arn:aws:iam::123456789012:user/someone")


class TestSendRequest:
    def test_sends_one_event_with_the_source(self, make_sdc_event_bus, make_event_capturing_session):
        session, captured = make_event_capturing_session()
        detail = mp.build_request_detail(["2026-11-22"], ["l2-cf-cam"], requester=REQUESTER)

        mp.send_request(detail, source="processing-request.L2-CloudFraction", boto_session=session)

        assert len(captured["entries"]) == 1
        entry = captured["entries"][0]
        assert entry == {
            "Source": "processing-request.L2-CloudFraction",
            "DetailType": "ManualProcessingEventDetail",
            "Detail": json.dumps(detail),
            "EventBusName": make_sdc_event_bus,
        }

    @pytest.mark.parametrize("code", ["AccessDeniedException", "ThrottlingException"])
    def test_a_client_error_is_raised_unchanged(self, session_with_put_events, code):
        """EventBridge refuses a source the role may not send by failing the whole call with AccessDeniedException,
        which reaches the CLI's dispatch as it is."""

        def put_events(**kwargs):
            raise ClientError({"Error": {"Code": code, "Message": "no"}}, "PutEvents")

        detail = mp.build_request_detail(["2026-11-22"], ["l1b-cam"], requester=REQUESTER)

        with pytest.raises(ClientError) as raised:
            mp.send_request(
                detail, source="processing-request.L2-CloudFraction", boto_session=session_with_put_events(put_events)
            )
        assert raised.value.response["Error"]["Code"] == code

    def test_raises_on_failed_entry(self, session_with_put_events):
        def put_events(**kwargs):
            return {
                "FailedEntryCount": 1,
                "Entries": [{"ErrorCode": "InternalFailure", "ErrorMessage": "internal error"}],
            }

        detail = mp.build_request_detail(["2026-11-22"], ["l1b-cam"], requester=REQUESTER)

        with pytest.raises(
            RuntimeError, match=r"\(InternalFailure: internal error\); nothing was sent\. Send it again"
        ):
            mp.send_request(
                detail,
                source="processing-request.GitHubActions-LiberaSDC-dev",
                boto_session=session_with_put_events(put_events),
            )


class TestStartManualProcessing:
    """``start_manual_processing`` sends the request with the sign-in's session, as the sign-in's role."""

    @pytest.mark.parametrize(
        ("identity_arn", "source"),
        [
            (TEAM_ROLE_LOGIN, "processing-request.L2-Unfiltering"),
            (POWER_USER_LOGIN, "processing-request.AWSReservedSSO_Project-Power-User_841e3eabbe0bb98f"),
            (PROJECT_ADMIN_LOGIN, "processing-request.AWSReservedSSO_Project-Admin_896b7e8a71238431"),
            (ADMINISTRATOR_ACCESS_LOGIN, "processing-request.AWSReservedSSO_AWSAdministratorAccess_b26fd0fad449c29d"),
            (CI_LOGIN, "processing-request.GitHubActions-LiberaSDC-dev"),
        ],
    )
    @pytest.mark.parametrize("steps", [["l2-unf-rad-cam"], ["l1b-rad", "l2-cf-cam"]])
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_sent_as_the_sign_in_role_with_its_session(self, mock_send, login, identity_arn, source, steps):
        """The CLI checks no role name: IAM decides whether the role may send, and the SDC which steps it may run."""
        sign_in = login(identity_arn)

        mp.start_manual_processing(["2026-11-22"], steps, profile_name="my-profile")

        sign_in.session_class.assert_called_once_with(profile_name="my-profile")
        assert mock_send.call_args.kwargs == {"source": source, "boto_session": sign_in.session}
        assert mock_send.call_args.args[0]["start_processing_step_ids"] == steps

    @patch("libera_utils.aws.manual_processing.send_request")
    def test_the_detail(self, mock_send, login):
        login(POWER_USER_LOGIN)

        request_id = mp.start_manual_processing(
            ["2026-11-22", "2026-11-23"], ["l2-unf-rad-cam"], campaign_id="unf-november"
        )

        detail = mock_send.call_args.args[0]
        assert detail["request_id"] == str(request_id)
        assert detail["requester"] == REQUESTER
        assert detail["campaign_id"] == "unf-november"
        assert detail["applicable_dates"] == ["2026-11-22", "2026-11-23"]
        assert detail["start_processing_step_ids"] == ["l2-unf-rad-cam"]
        assert detail["process_downstream"] is False

    @pytest.mark.parametrize(
        ("identity_arn", "requester"),
        [(CI_LOGIN, "GitHubActions"), (TEAM_ROLE_LOGIN, "botocore-session-1700000000")],
    )
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_the_requester_is_the_session_name_as_given(self, mock_send, login, identity_arn, requester):
        login(identity_arn)

        mp.start_manual_processing(["2026-11-22"], ["l1b-cam"])

        assert mock_send.call_args.args[0]["requester"] == requester

    @patch("libera_utils.aws.manual_processing.send_request")
    def test_a_sign_in_that_is_not_a_role_sends_nothing(self, mock_send, login):
        login("arn:aws:iam::123456789012:user/someone")

        with pytest.raises(ValueError, match="not a role sign-in"):
            mp.start_manual_processing(["2026-11-22"], ["l1b-cam"])

        mock_send.assert_not_called()

    @patch("libera_utils.aws.manual_processing.verify_request")
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_verify_reads_the_answer_to_this_request_with_the_same_session(self, mock_send, mock_verify, login):
        sign_in = login(TEAM_ROLE_LOGIN)

        request_id = mp.start_manual_processing(["2026-11-22"], ["l2-unf-rad-cam"], verify=True, wait_time=7)

        mock_verify.assert_called_once_with(str(request_id), boto_session=sign_in.session, wait_time=7)

    @patch("libera_utils.aws.manual_processing.verify_request")
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_no_verify_reads_nothing(self, mock_send, mock_verify, login):
        login(POWER_USER_LOGIN)

        mp.start_manual_processing(["2026-11-22"], ["l1b-cam"])

        mock_verify.assert_not_called()

    @patch("libera_utils.aws.manual_processing.verify_request")
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_a_refused_send_is_raised_unchanged_and_nothing_is_verified(self, mock_send, mock_verify, login):
        """The CLI's dispatch turns the refusal into one message; see ``tests/unit/test_cli.py``."""
        login(TEAM_ROLE_LOGIN)
        refusal = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "PutEvents")
        mock_send.side_effect = refusal

        with pytest.raises(ClientError) as raised:
            mp.start_manual_processing(["2026-11-22"], ["l2-cf-cam"], verify=True)

        assert raised.value is refusal
        mock_verify.assert_not_called()

    @patch("libera_utils.aws.manual_processing.send_request")
    def test_confirm_sees_the_request_and_its_source_before_sending(self, mock_send, login):
        login(TEAM_ROLE_LOGIN)
        calls = MagicMock()
        calls.attach_mock(mock_send, "send")
        calls.confirm.return_value = True

        request_id = mp.start_manual_processing(["2026-11-22"], ["l2-unf-rad-cam"], confirm=calls.confirm)

        assert [name for name, *_ in calls.mock_calls] == ["confirm", "send"]
        detail, source = calls.confirm.call_args.args
        assert source == "processing-request.L2-Unfiltering"
        assert detail == mock_send.call_args.args[0]
        assert detail["request_id"] == str(request_id)

    @patch("libera_utils.aws.manual_processing.verify_request")
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_confirm_declining_sends_nothing(self, mock_send, mock_verify, login):
        login(POWER_USER_LOGIN)
        confirm = MagicMock(return_value=False)

        request_id = mp.start_manual_processing(["2026-11-22"], ["l1b-cam"], verify=True, confirm=confirm)

        assert request_id is None
        confirm.assert_called_once()
        mock_send.assert_not_called()
        mock_verify.assert_not_called()

    @pytest.mark.parametrize(
        ("dates", "steps", "match"),
        [
            (["2026-11-31"], ["l1b-cam"], "'2026-11-31' is not a real date; use YYYY-MM-DD"),
            (["2026-11-22"], [], "at least one start step"),
        ],
    )
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_an_invalid_request_sends_nothing(self, mock_send, login, dates, steps, match):
        login(TEAM_ROLE_LOGIN)

        with pytest.raises(ValueError, match=match):
            mp.start_manual_processing(dates, steps)

        mock_send.assert_not_called()


class TestStepFunctionTrigger:
    """``step-function-trigger`` sends the same request with fewer options."""

    @pytest.mark.parametrize(
        ("identity_arn", "step", "source"),
        [
            (TEAM_ROLE_LOGIN, "l2-unf-rad-cam", "processing-request.L2-Unfiltering"),
            (POWER_USER_LOGIN, "l2-cf-cam", "processing-request.AWSReservedSSO_Project-Power-User_841e3eabbe0bb98f"),
            (POWER_USER_LOGIN, "l1b-rad", "processing-request.AWSReservedSSO_Project-Power-User_841e3eabbe0bb98f"),
        ],
    )
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_one_step_one_date_without_downstream(self, mock_send, login, identity_arn, step, source):
        sign_in = login(identity_arn)

        mp.step_function_trigger(step, "2030-01-01", profile_name="my-profile")

        sign_in.session_class.assert_called_once_with(profile_name="my-profile")
        assert mock_send.call_args.kwargs == {"source": source, "boto_session": sign_in.session}
        detail = mock_send.call_args.args[0]
        assert detail["applicable_dates"] == ["2030-01-01"]
        assert detail["start_processing_step_ids"] == [step]
        assert detail["process_downstream"] is False
        assert detail["run_config"] is None

    @patch("libera_utils.aws.manual_processing.send_request")
    def test_confirm_declining_sends_nothing(self, mock_send, login):
        login(TEAM_ROLE_LOGIN)
        confirm = MagicMock(return_value=False)

        assert mp.step_function_trigger("l2-unf-rad-cam", "2030-01-01", confirm=confirm) is None

        assert confirm.call_args.args[1] == "processing-request.L2-Unfiltering"
        mock_send.assert_not_called()


ACCEPTED_SPICE_JPSS = {"status": "accepted", "dates": ["2026-11-22"], "nodes": ["spice-jpss"], "edges": []}
RUNS_SPICE_JPSS = {
    "status": "runs",
    "ui": "https://dagster.example/runs",
    "runs": [{"date": "2026-11-22", "run_id": "run-1", "ui": "https://dagster.example/runs/run-1"}],
}


class TestVerifyRequest:
    """``--verify`` reads the SDC's answer from the request log, then the runs' archived products."""

    def test_accepted_request_with_its_products_archived(self, write_request_log, archive_product):
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)
        archive_product("JPSS-CK", "2026-11-22", "run-1", "ck.bsp")
        archive_product("JPSS-SPK", "2026-11-22", "run-1", "spk.bsp")

        result = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert result == {
            "entries": [ACCEPTED_SPICE_JPSS, RUNS_SPICE_JPSS],
            "archived": {"2026-11-22": {"JPSS-CK": "ck.bsp", "JPSS-SPK": "spk.bsp"}},
            "missing": {},
            "failed": [],
        }

    def test_products_not_archived_yet_are_missing(self, write_request_log, archive_product, caplog):
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)
        archive_product("JPSS-CK", "2026-11-22", "run-1", "ck.bsp")

        result = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert result["archived"] == {"2026-11-22": {"JPSS-CK": "ck.bsp"}}
        assert result["missing"] == {"2026-11-22": ["JPSS-SPK"]}
        assert any("not archived yet: 2026-11-22: JPSS-SPK" in record.message for record in caplog.records)

    def test_a_file_another_run_archived_does_not_count(self, write_request_log, archive_product):
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)
        archive_product("JPSS-CK", "2026-11-22", "an-older-run", "old-ck.bsp")
        archive_product("JPSS-SPK", "2026-11-22", "run-1", "spk.bsp")

        result = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert result["archived"] == {"2026-11-22": {"JPSS-SPK": "spk.bsp"}}
        assert result["missing"] == {"2026-11-22": ["JPSS-CK"]}

    def test_dagster_links_are_logged(self, write_request_log, caplog):
        caplog.set_level(logging.INFO, logger=mp.__name__)
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)

        mp.verify_request(
            request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0, check_products=False
        )

        messages = [record.message for record in caplog.records]
        assert any("run-1 for 2026-11-22 (https://dagster.example/runs/run-1)" in message for message in messages)
        assert f"All runs of request {request_id}: https://dagster.example/runs" in messages

    def test_only_daily_products_are_checked(self, write_request_log, archive_product, caplog):
        """A version-partitioned product (ADM-CAM's) is not archived under a day, so it is reported as not checked
        rather than missing."""
        caplog.set_level(logging.INFO, logger=mp.__name__)
        request_id = str(ULID())
        accepted = {**ACCEPTED_SPICE_JPSS, "nodes": ["spice-jpss", "aux-adm-cam"]}
        write_request_log(request_id, accepted)
        write_request_log(request_id, RUNS_SPICE_JPSS)
        archive_product("JPSS-CK", "2026-11-22", "run-1", "ck.bsp")
        archive_product("JPSS-SPK", "2026-11-22", "run-1", "spk.bsp")

        result = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert result["archived"] == {"2026-11-22": {"JPSS-CK": "ck.bsp", "JPSS-SPK": "spk.bsp"}}
        assert result["missing"] == {}
        not_checked = ", ".join(sorted(str(product) for product in ProcessingStepIdentifier.aux_adm_cam.products))
        assert f"Not checked, not daily products: {not_checked}." in [record.message for record in caplog.records]

    def test_failed_run_raises(self, write_request_log, archive_product):
        """A failed entry without will_retry (from an SDC that doesn't write it) counts as final."""
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)
        write_request_log(
            request_id, {"status": "failed", "date": "2026-11-22", "run_id": "run-1", "reason": "BatchJob failed"}
        )

        with pytest.raises(ValueError, match="the run for 2026-11-22 failed: BatchJob failed"):
            mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

    def test_a_run_failing_during_the_wait_stops_it(self, write_request_log, archive_product, monkeypatch):
        """The SDC writes a run's failure after its runs entry; the wait sees it and stops, without waiting out
        ``wait_time`` for products the run will never archive. The entry has no will_retry, so it counts as final."""
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)
        failure = {"status": "failed", "date": "2026-11-22", "run_id": "run-1", "reason": "BatchJob failed"}
        sleeps = []

        def sleep(seconds):
            if not sleeps:
                write_request_log(request_id, failure)
            sleeps.append(seconds)

        monkeypatch.setattr(mp, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleep))

        with pytest.raises(ValueError, match="the run for 2026-11-22 failed: BatchJob failed"):
            mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=3600)
        assert len(sleeps) == 1

    def test_a_retried_failure_is_waited_out(self, write_request_log, archive_product, caplog):
        """Dagster retries the run under the first run's id, so its products still count, and the result lists the
        failure."""
        request_id = str(ULID())
        retried = {
            "status": "failed",
            "date": "2026-11-22",
            "run_id": "run-1",
            "root_run_id": "run-1",
            "will_retry": True,
            "reason": "run worker did not start",
        }
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)
        write_request_log(request_id, retried)
        archive_product("JPSS-CK", "2026-11-22", "run-1", "ck.bsp")
        archive_product("JPSS-SPK", "2026-11-22", "run-1", "spk.bsp")

        result = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert result["archived"] == {"2026-11-22": {"JPSS-CK": "ck.bsp", "JPSS-SPK": "spk.bsp"}}
        assert result["missing"] == {}
        assert result["failed"] == [retried]
        warnings = [record.message for record in caplog.records if "Dagster retried it" in record.message]
        assert warnings == [
            f"Request {request_id}: the run for 2026-11-22 failed and Dagster retried it: run worker did not start."
        ]

    def test_a_retried_failure_during_the_wait_does_not_stop_it(self, write_request_log, archive_product, monkeypatch):
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)
        retried = {"status": "failed", "date": "2026-11-22", "run_id": "run-1", "will_retry": True, "reason": "r"}
        sleeps = []

        def sleep(seconds):
            if not sleeps:
                write_request_log(request_id, retried)
            else:
                archive_product("JPSS-CK", "2026-11-22", "run-1", "ck.bsp")
                archive_product("JPSS-SPK", "2026-11-22", "run-1", "spk.bsp")
            sleeps.append(seconds)

        monkeypatch.setattr(mp, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleep))

        result = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=3600)

        assert len(sleeps) == 2
        assert result["archived"] == {"2026-11-22": {"JPSS-CK": "ck.bsp", "JPSS-SPK": "spk.bsp"}}
        assert result["failed"] == [retried]

    def test_the_retry_failing_for_good_raises(self, write_request_log, archive_product):
        """The retry is a new run; its final failure names the first run as its root, which the runs entry lists."""
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)
        write_request_log(
            request_id,
            {"status": "failed", "date": "2026-11-22", "run_id": "run-1", "will_retry": True, "reason": "no worker"},
        )
        write_request_log(
            request_id,
            {
                "status": "failed",
                "date": "2026-11-22",
                "run_id": "run-2",
                "root_run_id": "run-1",
                "will_retry": False,
                "reason": "BatchJob failed",
            },
        )

        with pytest.raises(ValueError, match="the run for 2026-11-22 failed: BatchJob failed") as raised:
            mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=3600)
        assert "no worker" not in str(raised.value)

    def test_a_request_log_error_other_than_not_found_is_raised(self, write_request_log):
        """Only a stream that doesn't exist yet reads as no answer; any other error, such as access denied, is
        raised rather than reported as no answer."""
        session = boto3.Session(profile_name="test-profile")
        real_client = session.client

        def failing_logs_client(service_name, *args, **kwargs):
            client = real_client(service_name, *args, **kwargs)
            if service_name == "logs":

                def get_log_events(**kwargs):
                    raise ClientError(
                        {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}}, "GetLogEvents"
                    )

                client.get_log_events = get_log_events
            return client

        session.client = failing_logs_client

        with pytest.raises(ClientError, match="AccessDeniedException"):
            mp.verify_request(str(ULID()), boto_session=session, wait_time=0)

    def test_products_not_checked_when_asked(self, write_request_log):
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)
        write_request_log(request_id, RUNS_SPICE_JPSS)

        result = mp.verify_request(
            request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0, check_products=False
        )

        assert result == {
            "entries": [ACCEPTED_SPICE_JPSS, RUNS_SPICE_JPSS],
            "archived": {},
            "missing": {},
            "failed": [],
        }

    def test_rejected_request_raises_with_its_reason(self, write_request_log):
        request_id = str(ULID())
        write_request_log(request_id, {"status": "rejected", "reason": "a request needs a campaign_id"})

        with pytest.raises(ValueError, match="rejected request .*: a request needs a campaign_id"):
            mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

    def test_no_answer_yet_warns(self, write_request_log, caplog):
        request_id = str(ULID())

        result = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert result == {"entries": [], "archived": {}, "missing": {}, "failed": []}
        assert any("No answer to request" in record.message for record in caplog.records)

    def test_accepted_without_runs_yet_warns(self, write_request_log, caplog):
        request_id = str(ULID())
        write_request_log(request_id, ACCEPTED_SPICE_JPSS)

        result = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert result == {"entries": [ACCEPTED_SPICE_JPSS], "archived": {}, "missing": {}, "failed": []}
        assert any("runs had not started" in record.message for record in caplog.records)


class TestRequestStatus:
    """``--status`` looks a request up later, reading with the sign-in's session."""

    @pytest.mark.parametrize("identity_arn", [TEAM_ROLE_LOGIN, POWER_USER_LOGIN, CI_LOGIN])
    @patch("libera_utils.aws.manual_processing.verify_request")
    def test_reads_with_the_sign_in_session(self, mock_verify, login, identity_arn):
        sign_in = login(identity_arn)
        request_id = str(ULID())

        mp.request_status(request_id, profile_name="my-profile", wait_time=5)

        sign_in.session_class.assert_called_once_with(profile_name="my-profile")
        mock_verify.assert_called_once_with(request_id, boto_session=sign_in.session, wait_time=5)

    @patch("libera_utils.aws.manual_processing.verify_request")
    def test_an_id_that_is_not_a_request_id_raises(self, mock_verify, login):
        login(POWER_USER_LOGIN)

        with pytest.raises(ValueError, match="ULID"):
            mp.request_status("not-a-request-id")

        mock_verify.assert_not_called()


def _manual_processing_args(**changes) -> argparse.Namespace:
    """Build a manual-processing Namespace with one date and one start step, changed by ``changes``."""
    args = {
        "func": mp.manual_processing_cli_handler,
        "status": None,
        "applicable_dates": ["2026-11-23"],
        "start_date": None,
        "end_date": None,
        "start_steps": ["l1b-cam"],
        "process_downstream": False,
        "run_config": None,
        "campaign": None,
        "yes": False,
        "verify": False,
        "wait_time": mp.DEFAULT_VERIFY_WAIT_SECONDS,
        "profile": None,
    }
    args.update(changes)
    return argparse.Namespace(**args)


@patch("libera_utils.aws.manual_processing.start_manual_processing")
def test_manual_processing_cli_handler_passes_every_option(mock_start):
    args = _manual_processing_args(
        start_steps=["l1b-rad", "l1b-cam"],
        process_downstream=True,
        run_config='{"l1b-cam": {"algorithm_version": "==2.0.1"}}',
        campaign="l1b-november",
        verify=True,
        wait_time=30,
        profile="test-profile",
    )

    mp.manual_processing_cli_handler(args)

    mock_start.assert_called_once_with(
        ["2026-11-23"],
        ["l1b-rad", "l1b-cam"],
        profile_name="test-profile",
        process_downstream=True,
        run_config=mp.parse_run_config('{"l1b-cam": {"algorithm_version": "==2.0.1"}}'),
        campaign_id="l1b-november",
        verify=True,
        wait_time=30,
        confirm=mp._ask_before_sending,
    )


@patch("libera_utils.aws.manual_processing.start_manual_processing")
def test_manual_processing_cli_handler_waits_the_default_without_wait_time(mock_start):
    mp.manual_processing_cli_handler(_manual_processing_args(verify=True, wait_time=None))

    assert mock_start.call_args.kwargs["wait_time"] == mp.DEFAULT_VERIFY_WAIT_SECONDS


@pytest.mark.parametrize(("wait_time", "expected"), [(None, 0), (600, 600)])
@patch("libera_utils.aws.manual_processing.start_manual_processing")
@patch("libera_utils.aws.manual_processing.request_status")
def test_manual_processing_cli_handler_status_looks_up_the_request(mock_status, mock_start, wait_time, expected):
    request_id = str(ULID())
    args = _manual_processing_args(
        status=request_id, applicable_dates=None, start_steps=None, wait_time=wait_time, profile="test-profile"
    )

    mp.manual_processing_cli_handler(args)

    mock_status.assert_called_once_with(request_id, profile_name="test-profile", wait_time=expected)
    mock_start.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [{"start_steps": ["l1b-cam"]}, {"applicable_dates": ["2026-11-23"]}, {"verify": True}, {"campaign": "c"}],
)
@patch("libera_utils.aws.manual_processing.start_manual_processing")
@patch("libera_utils.aws.manual_processing.request_status")
def test_manual_processing_cli_handler_status_takes_no_request_options(mock_status, mock_start, changes):
    args = _manual_processing_args(status=str(ULID()), applicable_dates=None, start_steps=None)
    for name, value in changes.items():
        setattr(args, name, value)

    with pytest.raises(ValueError, match="--status looks up a request and takes only --wait-time and --profile"):
        mp.manual_processing_cli_handler(args)

    mock_status.assert_not_called()
    mock_start.assert_not_called()


@patch("libera_utils.aws.manual_processing.start_manual_processing")
def test_manual_processing_cli_handler_expands_a_date_range(mock_start):
    args = _manual_processing_args(applicable_dates=None, start_date="2026-11-22", end_date="2026-11-23")

    mp.manual_processing_cli_handler(args)

    assert mock_start.call_args.args[0] == [date(2026, 11, 22), date(2026, 11, 23)]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"applicable_dates": None, "start_date": "2026-11-22"}, "both --start-date and --end-date"),
        ({"applicable_dates": None, "end_date": "2026-11-22"}, "both --start-date and --end-date"),
        ({"end_date": "2026-11-24"}, "Only one of --applicable-dates or --start-date/--end-date"),
        (
            {"start_date": "2026-11-22", "end_date": "2026-11-24"},
            "Only one of --applicable-dates or --start-date/--end-date",
        ),
        ({"run_config": '{"l1b-cam": {"algorithm_version": "bad spec"}}'}, "bad spec"),
        ({"start_steps": None}, "--start-steps is required to send a request"),
    ],
)
@patch("libera_utils.aws.manual_processing.start_manual_processing")
def test_manual_processing_cli_handler_invalid_options_send_nothing(mock_start, changes, match):
    with pytest.raises(ValueError, match=match):
        mp.manual_processing_cli_handler(_manual_processing_args(**changes))
    mock_start.assert_not_called()


@pytest.mark.parametrize(("yes", "confirm"), [(False, mp._ask_before_sending), (True, None)])
@patch("libera_utils.aws.manual_processing.start_manual_processing")
def test_manual_processing_cli_handler_asks_unless_yes(mock_start, yes, confirm):
    """Every request is shown and confirmed, whatever its number of dates, unless -y."""
    mp.manual_processing_cli_handler(_manual_processing_args(yes=yes))

    assert mock_start.call_args.kwargs["confirm"] is confirm


def _step_function_trigger_args(**changes) -> argparse.Namespace:
    """Build a step-function-trigger Namespace for one team step and one day, changed by ``changes``."""
    args = {
        "func": mp.step_function_trigger_cli_handler,
        "algorithm_name": "l2-cf-cam",
        "applicable_day": "2030-01-01",
        "status": None,
        "yes": False,
        "verify": True,
        "wait_time": 60,
        "profile": "test-profile",
    }
    args.update(changes)
    return argparse.Namespace(**args)


@pytest.mark.parametrize(("wait_time", "expected"), [(60, 60), (None, mp.DEFAULT_VERIFY_WAIT_SECONDS)])
@patch("libera_utils.aws.manual_processing.step_function_trigger")
def test_step_function_trigger_cli_handler(mock_trigger, wait_time, expected):
    mp.step_function_trigger_cli_handler(_step_function_trigger_args(wait_time=wait_time))

    mock_trigger.assert_called_once_with(
        "l2-cf-cam",
        "2030-01-01",
        profile_name="test-profile",
        verify=True,
        wait_time=expected,
        confirm=mp._ask_before_sending,
    )


@patch("libera_utils.aws.manual_processing.step_function_trigger")
def test_step_function_trigger_cli_handler_with_yes_does_not_ask(mock_trigger):
    mp.step_function_trigger_cli_handler(_step_function_trigger_args(yes=True))

    assert mock_trigger.call_args.kwargs["confirm"] is None


@pytest.mark.parametrize(("wait_time", "expected"), [(None, 0), (600, 600)])
@patch("libera_utils.aws.manual_processing.step_function_trigger")
@patch("libera_utils.aws.manual_processing.request_status")
def test_step_function_trigger_cli_handler_status_looks_up_the_request(mock_status, mock_trigger, wait_time, expected):
    request_id = str(ULID())
    args = _step_function_trigger_args(
        status=request_id, algorithm_name=None, applicable_day=None, verify=False, wait_time=wait_time
    )

    mp.step_function_trigger_cli_handler(args)

    mock_status.assert_called_once_with(request_id, profile_name="test-profile", wait_time=expected)
    mock_trigger.assert_not_called()


@pytest.mark.parametrize(
    "changes", [{"algorithm_name": "l2-cf-cam"}, {"applicable_day": "2030-01-01"}, {"verify": True}, {"yes": True}]
)
@patch("libera_utils.aws.manual_processing.step_function_trigger")
@patch("libera_utils.aws.manual_processing.request_status")
def test_step_function_trigger_cli_handler_status_takes_no_request_options(mock_status, mock_trigger, changes):
    args = _step_function_trigger_args(status=str(ULID()), algorithm_name=None, applicable_day=None, verify=False)
    for name, value in changes.items():
        setattr(args, name, value)

    with pytest.raises(ValueError, match="--status looks up a request and takes only --wait-time and --profile"):
        mp.step_function_trigger_cli_handler(args)

    mock_status.assert_not_called()
    mock_trigger.assert_not_called()


@pytest.mark.parametrize("changes", [{"algorithm_name": None}, {"applicable_day": None}])
@patch("libera_utils.aws.manual_processing.step_function_trigger")
def test_step_function_trigger_cli_handler_needs_a_step_and_a_day(mock_trigger, changes):
    with pytest.raises(ValueError, match="algorithm_name and applicable_day are required to send a request"):
        mp.step_function_trigger_cli_handler(_step_function_trigger_args(**changes))

    mock_trigger.assert_not_called()


class TestAskBeforeSending:
    """The CLI shows the whole request and sends it only on ``y`` or ``yes``."""

    DETAIL = {
        "request_id": "01KBZ0000000000000000000AB",
        "requester": REQUESTER,
        "campaign_id": "unf-november",
        "applicable_dates": ["2026-11-03", "2026-11-01", "2026-11-02"],
        "start_processing_step_ids": ["l2-unf-rad-cam"],
        "process_downstream": True,
        "run_config": {"l2-unf-rad-cam": {"algorithm_version": "==1.4.0"}},
    }

    @pytest.mark.parametrize(
        ("answer", "sent"), [("y", True), ("Yes", True), ("n", False), ("", False), ("nope", False)]
    )
    @patch("builtins.input")
    def test_sends_only_on_yes(self, mock_input, answer, sent):
        mock_input.return_value = answer

        assert mp._ask_before_sending(self.DETAIL, "processing-request.l2-unfiltering") is sent

    @patch("builtins.input", return_value="n")
    def test_shows_everything_the_request_carries(self, mock_input):
        mp._ask_before_sending(self.DETAIL, "processing-request.l2-unfiltering")

        prompt = mock_input.call_args.args[0]
        for shown in (
            "processing-request.l2-unfiltering",
            REQUESTER,
            "01KBZ0000000000000000000AB",
            "unf-november",
            "2026-11-01 through 2026-11-03 (3 in all)",
            "l2-unf-rad-cam",
            "downstream steps: run",
            '{"l2-unf-rad-cam": {"algorithm_version": "==1.4.0"}}',
        ):
            assert shown in prompt

    @patch("builtins.input", return_value="n")
    def test_dates_that_are_not_a_range_are_listed(self, mock_input):
        detail = {**self.DETAIL, "applicable_dates": ["2026-11-01", "2026-11-05", "2026-11-12"], "run_config": None}

        mp._ask_before_sending(detail, "processing-request.L2-Unfiltering")

        prompt = mock_input.call_args.args[0]
        assert "2026-11-01, 2026-11-05, 2026-11-12 (3 in all)" in prompt
        assert "run config:       none" in prompt

    @patch("builtins.input", side_effect=EOFError)
    def test_no_terminal_raises(self, mock_input):
        with pytest.raises(ValueError, match="pass -y to send without asking"):
            mp._ask_before_sending(self.DETAIL, "processing-request.L2-Unfiltering")
