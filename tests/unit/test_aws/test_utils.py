"""Tests for AWS utils functions"""

import boto3
import pytest
from botocore.credentials import RefreshableCredentials
from moto import mock_aws

from libera_utils.aws import utils


def test_a_team_role_profile_refreshes_its_own_credentials(mock_aws_credentials, monkeypatch, tmp_path):
    """A team-role profile (``source_profile`` plus ``role_arn``) signs in as the team role through botocore, which
    assumes the role again before its credentials expire, so the CLI needs no role or refresh code of its own."""
    config_file = tmp_path / "config"
    config_file.write_text(
        "[profile l2-base]\nregion = us-west-2\n\n"
        "[profile l2-unfiltering]\nregion = us-west-2\nsource_profile = l2-base\n"
        "role_arn = arn:aws:iam::123456789012:role/L2Developer/L2-Unfiltering\n"
    )
    credentials_file = tmp_path / "credentials"
    credentials_file.write_text("[l2-base]\naws_access_key_id = testing\naws_secret_access_key = testing\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config_file))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials_file))
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    with mock_aws():
        session = boto3.Session(profile_name="l2-unfiltering")
        credentials = session.get_credentials()
        identity_arn = session.client("sts").get_caller_identity()["Arn"]

    assert isinstance(credentials, RefreshableCredentials)
    assert credentials.method == "assume-role"
    assert identity_arn.split(":", 5)[-1].startswith("assumed-role/L2-Unfiltering/")


def test_single_match_treats_partial_name_as_literal():
    """Regex metacharacters in partial_name are matched literally, not interpreted as a regex."""
    names = ["my.bucket", "myxbucket"]
    # As a literal substring, "my.bucket" matches only "my.bucket"; a regex "." would also match "myxbucket"
    # and make this ambiguous.
    assert utils._single_match_by_partial_name("my.bucket", names, resource_description="bucket") == "my.bucket"


@mock_aws
def test_find_bucket_ambiguity():
    """
    Test that find_bucket... raises ValueError if it finds 0 or >1 buckets.
    """
    s3 = boto3.client("s3", region_name="us-east-1")

    # Setup: Create two buckets that share a substring
    s3.create_bucket(Bucket="libera-l1b-cam-test-v1")
    s3.create_bucket(Bucket="libera-l1b-cam-test-v2")
    s3.create_bucket(Bucket="libera-l2-rad-test")

    session = boto3.Session()

    # Case 1: Ambiguity (finding 'l1b' matches v1 and v2)
    with pytest.raises(ValueError, match="Error finding a single bucket"):
        utils.find_bucket_in_account_by_partial_name(session, "l1b")

    # Case 2: No match
    with pytest.raises(ValueError, match="Error finding a single bucket"):
        utils.find_bucket_in_account_by_partial_name(session, "l0-packet")

    # Case 3: Success (Specific enough to match only one)
    # Matching "l2" should only find the one l2 bucket
    result = utils.find_bucket_in_account_by_partial_name(session, "l2")
    assert result == "libera-l2-rad-test"


@mock_aws
def test_find_event_bus_ambiguity():
    """Test that find_event_bus... raises ValueError if it finds 0 or >1 event buses."""
    events = boto3.client("events", region_name="us-east-1")
    events.create_event_bus(Name="SomeLiberaSDCEventBusOne")
    events.create_event_bus(Name="SomeLiberaSDCEventBusTwo")

    session = boto3.Session(region_name="us-east-1")

    # Ambiguity: two buses match
    with pytest.raises(ValueError, match="Error finding a single event bus"):
        utils.find_event_bus_in_account_by_partial_name(session, "LiberaSDCEventBus")

    # No match
    with pytest.raises(ValueError, match="Error finding a single event bus"):
        utils.find_event_bus_in_account_by_partial_name(session, "NonexistentBus")


@mock_aws
def test_find_dynamodb_table_ambiguity():
    """Test that find_dynamodb_table... raises ValueError if it finds 0 or >1 tables."""
    client = boto3.client("dynamodb", region_name="us-east-1")
    for name in ("SomeFileMetadataTableOne", "SomeFileMetadataTableTwo", "SomeDataAvailabilityTable"):
        client.create_table(
            TableName=name,
            KeySchema=[{"AttributeName": "PK", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "PK", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )

    session = boto3.Session(region_name="us-east-1")

    # Ambiguity: two tables match
    with pytest.raises(ValueError, match="Error finding a single DynamoDB table"):
        utils.find_dynamodb_table_in_account_by_partial_name(session, "FileMetadataTable")

    # No match
    with pytest.raises(ValueError, match="Error finding a single DynamoDB table"):
        utils.find_dynamodb_table_in_account_by_partial_name(session, "NonexistentTable")

    # Success: specific enough to match only one
    result = utils.find_dynamodb_table_in_account_by_partial_name(session, "DataAvailabilityTable")
    assert result == "SomeDataAvailabilityTable"


class TestSessionRegion:
    """Tests for _session_region deriving the region from the session's AWS configuration."""

    def test_returns_configured_region(self):
        """The session's configured region is returned."""
        session = boto3.Session(region_name="eu-central-1")
        assert utils._session_region(session) == "eu-central-1"

    def test_raises_when_no_region_configured(self):
        """A session with no region resolved raises a clear ValueError instead of guessing one."""
        session = boto3.Session(region_name=None)
        with pytest.raises(ValueError, match="No AWS region is configured"):
            utils._session_region(session)


class TestGetLoginRole:
    """A request is sent as the role the user signed in with."""

    def test_is_the_role_before_the_session_name(self):
        login = (
            "arn:aws:sts::123456789012:assumed-role/AWSReservedSSO_AWSAdministratorAccess_b26fd0fad449c29d/"
            "someone@lasp.colorado.edu"
        )
        assert utils.get_login_role(login) == "AWSReservedSSO_AWSAdministratorAccess_b26fd0fad449c29d"

    def test_of_a_team_role_has_no_path(self):
        login = "arn:aws:sts::123456789012:assumed-role/L2-Unfiltering/botocore-session-1700000000"
        assert utils.get_login_role(login) == "L2-Unfiltering"

    def test_a_sign_in_that_is_not_a_role_raises(self):
        with pytest.raises(ValueError, match="which is not a role sign-in .*--profile"):
            utils.get_login_role("arn:aws:iam::123456789012:user/someone")
