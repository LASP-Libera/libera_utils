"""Tests for the manual_processing module (manual processing requests via the SDC event bus)."""

import argparse
import json
from datetime import date, datetime
from unittest.mock import patch

import boto3
import pytest
from ulid import ULID

from libera_utils.aws import manual_processing as mp
from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier

REQUESTER = "someone@lasp.colorado.edu"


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
            (["2026-02-30"], ["l1b-cam"], "day is out of range"),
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

    def test_end_before_start_raises(self):
        with pytest.raises(ValueError, match="before start date"):
            mp.expand_date_range("2026-11-23", "2026-11-22")


class TestTeamForSteps:
    """The team, and so the source and role, comes from the start steps."""

    def test_one_team(self):
        steps = [ProcessingStepIdentifier.l2_cf_cam, ProcessingStepIdentifier.l2_cf_cam_camtime]
        assert mp.team_for_steps(steps) == "L2-CloudFraction"

    def test_steps_no_team_owns_are_admin(self):
        steps = [ProcessingStepIdentifier.l1b_rad, ProcessingStepIdentifier.l1b_cam]
        assert mp.team_for_steps(steps) == mp.ADMIN_TEAM

    @pytest.mark.parametrize(
        "steps",
        [
            [ProcessingStepIdentifier.l2_cf_cam, ProcessingStepIdentifier.l2_unf_rad_cam],
            [ProcessingStepIdentifier.l2_cf_cam, ProcessingStepIdentifier.l1b_cam],
        ],
    )
    def test_steps_of_two_teams_raise(self, steps):
        with pytest.raises(ValueError, match="must all belong to one team"):
            mp.team_for_steps(steps)

    @pytest.mark.parametrize(
        ("team", "source"),
        [
            ("L2-CloudFraction", "processing-request.l2-cloudfraction"),
            ("L2-Unfiltering", "processing-request.l2-unfiltering"),
            (mp.ADMIN_TEAM, "processing-request.admin"),
        ],
    )
    def test_source_is_the_team_lowercased(self, team, source):
        assert mp.request_source(team) == source


@pytest.mark.parametrize(
    ("arn", "requester"),
    [
        (
            "arn:aws:sts::123456789012:assumed-role/AWSReservedSSO_L2-devs_0123abcd/someone@lasp.colorado.edu",
            "someone@lasp.colorado.edu",
        ),
        ("arn:aws:iam::123456789012:user/someone", "someone"),
    ],
)
def test_requester_is_the_last_part_of_the_identity_arn(arn, requester):
    assert mp.requester_from_identity(arn) == requester


class TestSendRequest:
    def test_sends_one_event_with_the_source(self, make_sdc_event_bus, make_event_capturing_session):
        session, captured = make_event_capturing_session()
        detail = mp.build_request_detail(["2026-11-22"], ["l2-cf-cam"], requester=REQUESTER)

        mp.send_request(detail, source="processing-request.l2-cloudfraction", boto_session=session)

        assert len(captured["entries"]) == 1
        entry = captured["entries"][0]
        assert entry == {
            "Source": "processing-request.l2-cloudfraction",
            "DetailType": "ManualProcessingEventDetail",
            "Detail": json.dumps(detail),
            "EventBusName": make_sdc_event_bus,
        }

    def test_raises_on_failed_entry(self, make_sdc_event_bus):
        session = boto3.Session(profile_name="test-profile")
        real_client = session.client

        def failing_put_client(service_name, *args, **kwargs):
            client = real_client(service_name, *args, **kwargs)
            if service_name == "events":
                client.put_events = lambda **kwargs: {"FailedEntryCount": 1, "Entries": [{"ErrorCode": "Boom"}]}
            return client

        session.client = failing_put_client
        detail = mp.build_request_detail(["2026-11-22"], ["l1b-cam"], requester=REQUESTER)

        with pytest.raises(RuntimeError, match="Failed to put the manual processing request"):
            mp.send_request(detail, source="processing-request.admin", boto_session=session)


class TestStartManualProcessing:
    """``start_manual_processing`` finds the team, picks the session and sends the request."""

    @patch("libera_utils.aws.manual_processing.send_request")
    @patch("libera_utils.aws.manual_processing.get_l2_team_role_session")
    def test_team_steps_are_sent_as_the_team(self, mock_team_session, mock_send, mock_s3_context_with_profile):
        request_id = mp.start_manual_processing(
            ["2026-11-22", "2026-11-23"],
            ["l2-unf-rad-cam"],
            profile_name="test-profile",
            campaign_id="unf-november",
        )

        mock_team_session.assert_called_once_with(profile_name="test-profile", role_name="L2Developer/L2-Unfiltering")
        mock_send.assert_called_once()
        detail = mock_send.call_args.args[0]
        assert mock_send.call_args.kwargs == {
            "source": "processing-request.l2-unfiltering",
            "boto_session": mock_team_session.return_value,
        }
        assert detail["request_id"] == str(request_id)
        assert detail["campaign_id"] == "unf-november"
        assert detail["applicable_dates"] == ["2026-11-22", "2026-11-23"]
        assert detail["start_processing_step_ids"] == ["l2-unf-rad-cam"]
        assert detail["process_downstream"] is False

    @patch("libera_utils.aws.manual_processing.send_request")
    @patch("libera_utils.aws.manual_processing.get_l2_team_role_session")
    def test_steps_no_team_owns_are_sent_as_admin_with_the_callers_session(
        self, mock_team_session, mock_send, mock_s3_context_with_profile
    ):
        mp.start_manual_processing(["2026-11-22"], ["l1b-rad", "l1b-cam"], profile_name="test-profile")

        mock_team_session.assert_not_called()
        assert mock_send.call_args.kwargs["source"] == "processing-request.admin"
        assert mock_send.call_args.kwargs["boto_session"].profile_name == "test-profile"

    @patch("libera_utils.aws.manual_processing.send_request")
    @patch("libera_utils.aws.manual_processing.get_l2_team_role_session")
    def test_requester_is_the_callers_own_identity(self, mock_team_session, mock_send, mock_s3_context_with_profile):
        mp.start_manual_processing(["2026-11-22"], ["l2-cf-cam"], profile_name="test-profile")

        identity = boto3.Session(profile_name="test-profile").client("sts").get_caller_identity()
        assert mock_send.call_args.args[0]["requester"] == identity["Arn"].rsplit("/", 1)[-1]

    @patch("libera_utils.aws.manual_processing.send_request")
    def test_steps_of_two_teams_send_nothing(self, mock_send, mock_s3_context_with_profile):
        with pytest.raises(ValueError, match="must all belong to one team"):
            mp.start_manual_processing(["2026-11-22"], ["l2-cf-cam", "l1b-cam"], profile_name="test-profile")
        mock_send.assert_not_called()

    @patch("libera_utils.aws.manual_processing.send_request")
    def test_no_start_steps_send_nothing(self, mock_send, mock_s3_context_with_profile):
        with pytest.raises(ValueError, match="at least one start step"):
            mp.start_manual_processing(["2026-11-22"], [], profile_name="test-profile")
        mock_send.assert_not_called()

    @patch("libera_utils.aws.manual_processing.verify_request")
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_verify_reads_the_answer_to_this_request(self, mock_send, mock_verify, mock_s3_context_with_profile):
        request_id = mp.start_manual_processing(
            ["2026-11-22"], ["l1b-cam"], profile_name="test-profile", verify=True, wait_time=7
        )

        mock_verify.assert_called_once_with(
            str(request_id), boto_session=mock_send.call_args.kwargs["boto_session"], wait_time=7
        )

    @patch("libera_utils.aws.manual_processing.verify_request")
    @patch("libera_utils.aws.manual_processing.send_request")
    def test_no_verify_reads_nothing(self, mock_send, mock_verify, mock_s3_context_with_profile):
        mp.start_manual_processing(["2026-11-22"], ["l1b-cam"], profile_name="test-profile")
        mock_verify.assert_not_called()


class TestStepFunctionTrigger:
    """``step-function-trigger`` sends the same request with fewer options, for team steps only."""

    @patch("libera_utils.aws.manual_processing.send_request")
    @patch("libera_utils.aws.manual_processing.get_l2_team_role_session")
    def test_one_team_step_one_date_without_downstream(
        self, mock_team_session, mock_send, mock_s3_context_with_profile
    ):
        mp.step_function_trigger("l2-cf-cam", "2030-01-01", profile_name="test-profile")

        mock_team_session.assert_called_once_with(profile_name="test-profile", role_name="L2Developer/L2-CloudFraction")
        detail = mock_send.call_args.args[0]
        assert mock_send.call_args.kwargs["source"] == "processing-request.l2-cloudfraction"
        assert detail["applicable_dates"] == ["2030-01-01"]
        assert detail["start_processing_step_ids"] == ["l2-cf-cam"]
        assert detail["process_downstream"] is False
        assert detail["run_config"] is None

    @patch("libera_utils.aws.manual_processing.send_request")
    def test_a_step_no_team_owns_is_refused(self, mock_send, mock_s3_context_with_profile):
        with pytest.raises(ValueError, match="Only SDC developers may request SDC-owned steps"):
            mp.step_function_trigger("l1b-rad", "2030-01-01", profile_name="test-profile")
        mock_send.assert_not_called()


class TestVerifyRequest:
    """``--verify`` reads the SDC's answer from the request log."""

    def test_accepted_request_returns_its_runs(self, write_request_log):
        request_id = str(ULID())
        accepted = {"status": "accepted", "dates": ["2026-11-22"], "nodes": ["l1b-cam"], "edges": []}
        runs = {
            "status": "runs",
            "ui": "https://dagster.example/runs",
            "runs": [{"date": "2026-11-22", "run_id": "run-1", "ui": "https://dagster.example/runs/run-1"}],
        }
        write_request_log(request_id, accepted)
        write_request_log(request_id, runs)

        entries = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert entries == [accepted, runs]

    def test_rejected_request_raises_with_its_reason(self, write_request_log):
        request_id = str(ULID())
        write_request_log(request_id, {"status": "rejected", "reason": "a request needs a campaign_id"})

        with pytest.raises(ValueError, match="rejected request .*: a request needs a campaign_id"):
            mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

    def test_no_answer_yet_warns(self, write_request_log, caplog):
        request_id = str(ULID())

        entries = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert entries == []
        assert any("No answer to request" in record.message for record in caplog.records)

    def test_accepted_without_runs_yet_warns(self, write_request_log, caplog):
        request_id = str(ULID())
        accepted = {"status": "accepted", "dates": ["2026-11-22"], "nodes": ["l1b-cam"], "edges": []}
        write_request_log(request_id, accepted)

        entries = mp.verify_request(request_id, boto_session=boto3.Session(profile_name="test-profile"), wait_time=0)

        assert entries == [accepted]
        assert any("runs had not started" in record.message for record in caplog.records)


def _manual_processing_args(**changes) -> argparse.Namespace:
    """Build a manual-processing Namespace with one date and one start step, changed by ``changes``."""
    args = {
        "func": mp.manual_processing_cli_handler,
        "applicable_dates": ["2026-11-23"],
        "start_date": None,
        "end_date": None,
        "start_steps": ["l1b-cam"],
        "process_downstream": False,
        "run_config": None,
        "campaign": None,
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
        [date(2026, 11, 23)],
        ["l1b-rad", "l1b-cam"],
        profile_name="test-profile",
        process_downstream=True,
        run_config=mp.parse_run_config('{"l1b-cam": {"algorithm_version": "==2.0.1"}}'),
        campaign_id="l1b-november",
        verify=True,
        wait_time=30,
    )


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
        ({"end_date": "2026-11-24"}, "not both"),
        ({"run_config": '{"l1b-cam": {"algorithm_version": "bad spec"}}'}, "bad spec"),
    ],
)
@patch("libera_utils.aws.manual_processing.start_manual_processing")
def test_manual_processing_cli_handler_invalid_options_send_nothing(mock_start, changes, match):
    with pytest.raises(ValueError, match=match):
        mp.manual_processing_cli_handler(_manual_processing_args(**changes))
    mock_start.assert_not_called()


@pytest.mark.parametrize("answer", ["", "y", "yes"])
@patch("builtins.input")
@patch("libera_utils.aws.manual_processing.start_manual_processing")
def test_manual_processing_cli_handler_many_dates_are_sent_unless_the_user_says_no(mock_start, mock_input, answer):
    mock_input.return_value = answer
    args = _manual_processing_args(applicable_dates=None, start_date="2026-11-01", end_date="2026-11-04")

    mp.manual_processing_cli_handler(args)

    mock_input.assert_called_once()
    mock_start.assert_called_once()


@pytest.mark.parametrize("answer", ["n", "No"])
@patch("builtins.input")
@patch("libera_utils.aws.manual_processing.start_manual_processing")
def test_manual_processing_cli_handler_many_dates_cancelled_send_nothing(mock_start, mock_input, answer):
    mock_input.return_value = answer
    args = _manual_processing_args(applicable_dates=["2026-11-01", "2026-11-05", "2026-11-12", "2026-11-20"])

    mp.manual_processing_cli_handler(args)

    mock_input.assert_called_once()
    mock_start.assert_not_called()


@patch("builtins.input")
@patch("libera_utils.aws.manual_processing.start_manual_processing")
def test_manual_processing_cli_handler_three_dates_do_not_ask(mock_start, mock_input):
    args = _manual_processing_args(applicable_dates=None, start_date="2026-11-01", end_date="2026-11-03")

    mp.manual_processing_cli_handler(args)

    mock_input.assert_not_called()
    mock_start.assert_called_once()


@patch("libera_utils.aws.manual_processing.step_function_trigger")
def test_step_function_trigger_cli_handler(mock_trigger):
    args = argparse.Namespace(
        func=mp.step_function_trigger_cli_handler,
        algorithm_name="l2-cf-cam",
        applicable_day="2030-01-01",
        wait_time=60,
        verify=True,
        profile="test-profile",
    )

    mp.step_function_trigger_cli_handler(args)

    mock_trigger.assert_called_once_with(
        "l2-cf-cam", "2030-01-01", profile_name="test-profile", verify=True, wait_time=60
    )
