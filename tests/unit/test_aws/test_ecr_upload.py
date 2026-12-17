"""File for testing ECR upload module"""

import argparse
import base64
import json
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock

import boto3
import docker
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws
from moto.core import set_initial_no_auth_action_count

import libera_utils.aws.ecr_upload as ecr_upload
from libera_utils.aws.ecr_upload import (
    DockerConfigManager,
    ImageTagAlreadyExistsError,
    _existing_version_tags,
    _get_fresh_ecr_auth,
    _process_push_logs,
    _push_single_tag,
    _split_local_image_reference,
    build_docker_image,
    push_image_to_ecr,
)
from libera_utils.constants import ProcessingStepIdentifier

# Both wordings of Amazon ECR's refusal of a tag that already exists in an immutable repository.
ECR_TAG_EXISTS_ERRORS = [
    "tag invalid: The image tag '1.2.3' already exists in the 'l1b-rad-docker-repo' repository and cannot be "
    "overwritten because the repository is immutable.",
    "tag invalid: The image tag '1.2.3' already exists in the 'l1b-rad-docker-repo' repository and cannot be "
    "overwritten because the tag is immutable.",
]
ECR_REPOSITORY = "123456789012.dkr.ecr.us-west-2.amazonaws.com/l1b-rad-docker-repo"
ECR_CONSOLE_URL = (
    "https://us-west-2.console.aws.amazon.com/ecr/repositories/private/123456789012/l1b-rad-docker-repo"
    "?region=us-west-2"
)


def test_docker_config_manager():
    with DockerConfigManager() as dcfg:
        # When no override, this should just be None
        assert dcfg.dockercfg_path is None

    with DockerConfigManager(override_default_config=True) as dcfg:
        # When overriding, we make a minimal temp config file to pass to the DockerClient.login method
        assert dcfg.dockercfg_path is not None
        assert Path(dcfg.dockercfg_path).exists()
        config_file = Path(dcfg.dockercfg_path) / "config.json"
        assert config_file.is_file()
        with config_file.open("r") as f:
            s = f.read()
            d = json.loads(s)
            assert d == {"auths": {}, "HttpHeaders": {}}

    assert not config_file.exists()  # Ensure temp config gets cleaned up correctly


def test_build_docker_image(test_data_path):
    """Test building a docker image programmatically.
    This mocks the Docker client to avoid needing a real Docker daemon."""
    # Create a mock Docker client
    mock_docker_client = mock.MagicMock(spec=docker.DockerClient)

    # Mock the build logs
    mock_logs = [
        {"stream": "Step 1/3 : FROM python:3.9\n"},
        {"stream": "Step 2/3 : COPY . /app\n"},
        {"stream": 'Step 3/3 : CMD ["python", "app.py"]\n'},
        {"stream": "Successfully built abc123\n"},
    ]

    # Configure the mock client's images.build() method
    mock_docker_client.images.build.return_value = (mock.MagicMock(), mock_logs)

    # Mock docker.from_env to return our mock client
    with mock.patch("docker.from_env", return_value=mock_docker_client):
        build_docker_image(context_dir=test_data_path / "docker_test", image_name="test-image", target="test-target")

        # Verify build was called with expected arguments
        assert mock_docker_client.images.build.called
        call_args = mock_docker_client.images.build.call_args
        assert call_args[1]["target"] == "test-target"
        assert call_args[1]["tag"] == "test-image:latest"
        assert call_args[1]["platform"] == "linux/amd64"


@pytest.mark.parametrize(
    ("image_reference", "image_tag", "expected"),
    [
        # Preferred syntax: the tag rides along with the image name.
        ("my-image:1.2.3", None, ("my-image", "1.2.3")),
        ("my-image:latest", None, ("my-image", "latest")),
        ("repo/my-image:1.2.3", None, ("repo/my-image", "1.2.3")),
        # Deprecated syntax: bare name plus a separate tag.
        ("my-image", "1.2.3", ("my-image", "1.2.3")),
        # Both syntaxes together, in agreement, is allowed.
        ("my-image:1.2.3", "1.2.3", ("my-image", "1.2.3")),
        # A colon in a registry host:port is not a tag separator.
        ("localhost:5000/my-image:1.2.3", None, ("localhost:5000/my-image", "1.2.3")),
        ("localhost:5000/my-image", "1.2.3", ("localhost:5000/my-image", "1.2.3")),
    ],
)
def test_split_local_image_reference(image_reference, image_tag, expected):
    """Both the `image-name:tag` and the deprecated separate-tag syntaxes resolve to the same (name, tag) pair."""
    assert _split_local_image_reference(image_reference, image_tag) == expected


@pytest.mark.parametrize(
    ("image_reference", "image_tag", "match"),
    [
        ("my-image:1.2.3", "4.5.6", "Conflicting local image tags"),
        # 'latest' is not assumed, so a reference with no tag at all is rejected.
        ("my-image", None, "No tag given for local image"),
        # The colon here is a registry port, not a tag, so this reference is untagged too.
        ("localhost:5000/my-image", None, "No tag given for local image"),
        ("my-image:", None, "ends in ':' with no tag"),
        (":1.2.3", None, "no image name before"),
        ("my-image@sha256:abc123", None, "Digest references are not supported"),
        ("my-image", "", "empty image tag"),
    ],
)
def test_split_local_image_reference_invalid(image_reference, image_tag, match):
    """Malformed references, digest references, and disagreeing tags are rejected with an explanatory error."""
    with pytest.raises(ValueError, match=match):
        _split_local_image_reference(image_reference, image_tag)


@pytest.mark.parametrize(
    ("image_name", "image_tag", "expected_name", "expected_tag"),
    [
        ("test-image:1.2.3", None, "test-image", "1.2.3"),
        ("test-image", "1.2.3", "test-image", "1.2.3"),
    ],
)
@mock.patch("libera_utils.aws.ecr_upload.put_new_algorithm_image_event")
@mock.patch("libera_utils.aws.ecr_upload.push_image_to_ecr")
@mock.patch("libera_utils.aws.ecr_upload.boto3.Session")
def test_ecr_upload_cli_handler_image_reference_forms(
    mock_session_class,
    mock_push_image_to_ecr,
    mock_put_event,
    image_name,
    image_tag,
    expected_name,
    expected_tag,
):
    """The handler resolves the local image reference, whichever syntax was used, before pushing."""
    mock_push_image_to_ecr.return_value = {"latest": "sha256:aaa"}

    args = argparse.Namespace(
        func=ecr_upload.ecr_upload_cli_handler,
        algorithm_name="l1b-rad",
        image_name=image_name,
        image_tag=image_tag,
        ecr_tags=None,
        ignore_docker_config=False,
        profile=None,
        verbose=False,
        verify=False,
        timeout=300.0,
    )

    ecr_upload.ecr_upload_cli_handler(args)

    mock_push_image_to_ecr.assert_called_once_with(
        expected_name,
        expected_tag,
        ProcessingStepIdentifier("l1b-rad"),
        ecr_image_tags=None,
        ignore_docker_config=False,
        boto_session=mock_session_class.return_value,
    )


@pytest.mark.parametrize(
    ("image_name", "image_tag", "expect_warning", "suggested_name"),
    [
        ("test-image:1.2.3", None, False, None),
        ("test-image", "1.2.3", True, "test-image"),
        # The suggested command must use the resolved name: the colon here is a registry port, not a tag.
        ("localhost:5000/my-image", "1.2.3", True, "localhost:5000/my-image"),
    ],
)
@mock.patch("libera_utils.aws.ecr_upload.logger")
@mock.patch("libera_utils.aws.ecr_upload.put_new_algorithm_image_event")
@mock.patch("libera_utils.aws.ecr_upload.push_image_to_ecr")
@mock.patch("libera_utils.aws.ecr_upload.boto3.Session")
def test_ecr_upload_cli_handler_warns_on_deprecated_image_tag(
    mock_session_class,
    mock_push_image_to_ecr,
    mock_put_event,
    mock_logger,
    image_name,
    image_tag,
    expect_warning,
    suggested_name,
):
    """Using --image-tag logs a deprecation warning pointing at the `image-name:tag` syntax."""
    mock_push_image_to_ecr.return_value = {"latest": "sha256:aaa"}

    args = argparse.Namespace(
        func=ecr_upload.ecr_upload_cli_handler,
        algorithm_name="l1b-rad",
        image_name=image_name,
        image_tag=image_tag,
        ecr_tags=None,
        ignore_docker_config=False,
        profile=None,
        verbose=False,
        verify=False,
        timeout=300.0,
    )

    ecr_upload.ecr_upload_cli_handler(args)

    deprecation_warnings = [
        call for call in mock_logger.warning.call_args_list if "--image-tag is deprecated" in call.args[0]
    ]
    assert bool(deprecation_warnings) is expect_warning
    if expect_warning:
        # The warning shows the equivalent preferred invocation, built from the resolved name and tag.
        assert deprecation_warnings[0].args[1:] == ("l1b-rad", suggested_name, image_tag)


@mock.patch("libera_utils.aws.ecr_upload.push_image_to_ecr")
@mock.patch("libera_utils.aws.ecr_upload.boto3.Session")
def test_ecr_upload_cli_handler_requires_a_tag(mock_session_class, mock_push_image_to_ecr):
    """An untagged image reference fails immediately: 'latest' is not assumed.

    The failure has to land before the session is made and anything is sent to AWS, rather than as a much
    later and vaguer "Local image not found" from inside the push.
    """
    args = argparse.Namespace(
        func=ecr_upload.ecr_upload_cli_handler,
        algorithm_name="l1b-rad",
        image_name="test-image",
        image_tag=None,
        ecr_tags=None,
        ignore_docker_config=False,
        profile=None,
        verbose=False,
        verify=False,
        timeout=300.0,
    )

    with pytest.raises(ValueError, match="No tag given for local image"):
        ecr_upload.ecr_upload_cli_handler(args)

    mock_session_class.assert_not_called()
    mock_push_image_to_ecr.assert_not_called()


@mock.patch("libera_utils.aws.ecr_upload.push_image_to_ecr")
@mock.patch("libera_utils.aws.ecr_upload.boto3.Session")
def test_ecr_upload_cli_handler_conflicting_tags(mock_session_class, mock_push_image_to_ecr):
    """A tag in the image reference that disagrees with --image-tag fails before any session or push work."""
    args = argparse.Namespace(
        func=ecr_upload.ecr_upload_cli_handler,
        algorithm_name="l1b-rad",
        image_name="test-image:1.2.3",
        image_tag="4.5.6",
        ecr_tags=None,
        ignore_docker_config=False,
        profile=None,
        verbose=False,
        verify=False,
        timeout=300.0,
    )

    with pytest.raises(ValueError, match="Conflicting local image tags"):
        ecr_upload.ecr_upload_cli_handler(args)

    mock_session_class.assert_not_called()
    mock_push_image_to_ecr.assert_not_called()


@pytest.mark.parametrize(
    ("algorithm_name", "image_name", "image_tag", "ecr_tags", "ignore_docker_config", "profile"),
    [
        ("l1b-cam", "test-image", "latest", None, True, None),
        ("l1b-rad", "test-image", "latest", ["latest", "v1.0"], False, "test-profile"),
        ("l2-cf-cam", "test-image", "latest", ["latest"], False, "test-profile"),
    ],
)
@mock.patch("libera_utils.aws.ecr_upload.put_new_algorithm_image_event")
@mock.patch("libera_utils.aws.ecr_upload.push_image_to_ecr")
@mock.patch("libera_utils.aws.ecr_upload.boto3.Session")
def test_ecr_upload_cli_handler(
    mock_session_class,
    mock_push_image_to_ecr,
    mock_put_event,
    image_name,
    algorithm_name,
    image_tag,
    ecr_tags,
    ignore_docker_config,
    profile,
):
    """The handler signs in with the profile, assuming no role, and forwards the session to push_image_to_ecr."""
    # The handler always registers after uploading, so push_image_to_ecr must return a {tag: digest} mapping.
    effective_tags = ecr_tags or ["latest"]
    mock_push_image_to_ecr.return_value = {tag: f"sha256:{tag}" for tag in effective_tags}

    # Make the input namespace object
    args = argparse.Namespace(
        func=ecr_upload.ecr_upload_cli_handler,
        algorithm_name=algorithm_name,
        image_name=image_name,
        image_tag=image_tag,
        ecr_tags=ecr_tags,
        ignore_docker_config=ignore_docker_config,
        profile=profile,
        verbose=False,
        verify=False,
        timeout=300.0,
    )

    ecr_upload.ecr_upload_cli_handler(args)

    expected_algorithm = ProcessingStepIdentifier(algorithm_name)
    mock_session_class.assert_called_once_with(profile_name=profile)
    mock_push_image_to_ecr.assert_called_once_with(
        image_name,
        image_tag,
        expected_algorithm,
        ecr_image_tags=ecr_tags,
        ignore_docker_config=ignore_docker_config,
        boto_session=mock_session_class.return_value,
    )


@mock_aws
@mock.patch("libera_utils.aws.ecr_upload.put_new_algorithm_image_event")
@mock.patch("libera_utils.aws.ecr_upload._get_fresh_ecr_auth")
@mock.patch("docker.from_env")
def test_ecr_upload_cli_handler_refused_during_push(
    mock_docker_from_env, mock_get_auth, mock_put_event, make_ecr_repository, monkeypatch
):
    """A version tag taken after the check is refused by ECR mid-push: the error names it, and nothing is registered."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2")
    # The handler signs in with the ambient credentials, in this region.
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    mock_get_auth.return_value = {"username": "AWS", "password": "test-password"}
    mock_docker_client = MagicMock()
    mock_docker_client.images.get.return_value = MagicMock()
    mock_docker_client.api.push.return_value = [{"errorDetail": {"message": ECR_TAG_EXISTS_ERRORS[1]}}]
    mock_docker_from_env.return_value = mock_docker_client

    args = argparse.Namespace(
        func=ecr_upload.ecr_upload_cli_handler,
        algorithm_name="l1b-rad",
        image_name="test-image:1.2.3",
        image_tag=None,
        ecr_tags=["latest", "1.2.3"],
        ignore_docker_config=False,
        profile=None,
        verbose=False,
        verify=False,
        timeout=300.0,
    )

    with pytest.raises(ImageTagAlreadyExistsError, match="Tag '1.2.3' is already in use in ECR repository") as excinfo:
        ecr_upload.ecr_upload_cli_handler(args)

    assert ECR_REPOSITORY in str(excinfo.value)
    assert ECR_CONSOLE_URL in str(excinfo.value)
    # Only the refused version tag was attempted: "latest" was not moved and nothing was retried.
    mock_docker_client.api.push.assert_called_once()
    assert mock_docker_client.api.push.call_args.args[0] == f"{ECR_REPOSITORY}:1.2.3"
    mock_put_event.assert_not_called()


@mock_aws
@mock.patch("libera_utils.aws.ecr_upload.put_new_algorithm_image_event")
@mock.patch("docker.from_env")
def test_ecr_upload_cli_handler_existing_version_tag(
    mock_docker_from_env, mock_put_event, make_ecr_repository, monkeypatch
):
    """Pushing a version tag the repository already holds fails before any push, and registers nothing."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2", ("1.2.3",))
    # The handler signs in with the ambient credentials, in this region.
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    mock_docker_client = MagicMock()
    mock_docker_client.images.get.return_value = MagicMock()
    mock_docker_from_env.return_value = mock_docker_client

    args = argparse.Namespace(
        func=ecr_upload.ecr_upload_cli_handler,
        algorithm_name="l1b-rad",
        image_name="test-image:1.2.3",
        image_tag=None,
        ecr_tags=["latest", "1.2.3"],
        ignore_docker_config=False,
        profile=None,
        verbose=False,
        verify=False,
        timeout=300.0,
    )

    with pytest.raises(ImageTagAlreadyExistsError, match="Tag '1.2.3' is already in use in ECR repository") as excinfo:
        ecr_upload.ecr_upload_cli_handler(args)

    assert ECR_REPOSITORY in str(excinfo.value)
    assert ECR_CONSOLE_URL in str(excinfo.value)
    assert "No tags were pushed." in str(excinfo.value)
    mock_docker_client.api.push.assert_not_called()
    mock_put_event.assert_not_called()


@pytest.mark.parametrize(
    ("ecr_tags", "expected_versions"),
    [
        (["latest", "1.2.3"], ["1.2.3"]),  # single concrete version alongside latest
        (["1.2.3", "1.2.4"], ["1.2.3", "1.2.4"]),  # every non-latest tag gets its own event
        (None, []),  # defaults to ["latest"] -> nothing concrete to register
        (["latest"], []),  # only latest -> nothing concrete to register
    ],
)
@mock.patch("libera_utils.aws.ecr_upload.put_new_algorithm_image_event")
@mock.patch("libera_utils.aws.ecr_upload.push_image_to_ecr")
@mock.patch("libera_utils.aws.ecr_upload.boto3.Session")
def test_ecr_upload_cli_handler_register(
    mock_session_class, mock_push_image_to_ecr, mock_put_event, ecr_tags, expected_versions
):
    """ecr-upload always registers: one NewAlgorithmImage event is emitted per non-'latest' ECR tag pushed."""
    # push_image_to_ecr returns a {tag: digest} mapping; the handler registers each non-'latest' tag and passes
    # its digest through to the event, reusing the session the push used.
    effective_tags = ecr_tags or ["latest"]
    pushed_digests = {tag: f"sha256:{tag}" for tag in effective_tags}
    mock_push_image_to_ecr.return_value = pushed_digests

    args = argparse.Namespace(
        func=ecr_upload.ecr_upload_cli_handler,
        algorithm_name="l1b-rad",
        image_name="my-image",
        image_tag="latest",
        ecr_tags=ecr_tags,
        ignore_docker_config=False,
        profile="test",
        verbose=False,
        verify=True,
        timeout=42.0,
    )

    ecr_upload.ecr_upload_cli_handler(args)

    expected_algorithm = ProcessingStepIdentifier("l1b-rad")
    if not expected_versions:
        # No concrete version -> no event emitted.
        mock_put_event.assert_not_called()
        return

    # The registration event(s) reuse the session the ECR push used: the profile's own sign-in.
    assert mock_put_event.call_count == len(expected_versions)
    for version, call in zip(expected_versions, mock_put_event.call_args_list, strict=True):
        assert call.args == (expected_algorithm, version)
        assert call.kwargs == {
            "boto_session": mock_session_class.return_value,
            "image_digest": pushed_digests[version],
            "verify": True,
            "timeout": 42.0,
        }


class TestGetFreshEcrAuth:
    """Test the _get_fresh_ecr_auth function."""

    def test_get_fresh_ecr_auth_success(self):
        """Test successful ECR authentication token retrieval using the provided session."""
        mock_session = MagicMock()
        mock_ecr_client = MagicMock()
        mock_session.client.return_value = mock_ecr_client

        # Mock the token response
        username = "AWS"
        password = "test-password-123"
        token = base64.b64encode(f"{username}:{password}".encode()).decode()
        mock_ecr_client.get_authorization_token.return_value = {
            "authorizationData": [{"authorizationToken": token, "expiresAt": "2024-01-01T00:00:00Z"}]
        }

        # Run the function
        result = _get_fresh_ecr_auth("us-west-2", boto_session=mock_session)

        assert result == {"username": username, "password": password}

        # Verify the ECR client was created from the provided session for the requested region.
        mock_session.client.assert_called_with("ecr", region_name="us-west-2")

    def test_get_fresh_ecr_auth_failure(self):
        """Test ECR authentication failure handling."""
        mock_session = MagicMock()
        mock_ecr_client = MagicMock()
        mock_session.client.return_value = mock_ecr_client

        # Set the side effect on the client method
        mock_ecr_client.get_authorization_token.side_effect = Exception("ECR error")

        with pytest.raises(Exception, match="ECR error"):
            _get_fresh_ecr_auth("us-west-2", boto_session=mock_session)


class TestPushSingleTag:
    """Test the _push_single_tag function."""

    @mock.patch("libera_utils.aws.ecr_upload._get_fresh_ecr_auth")
    def test_push_single_tag_success(self, mock_get_auth):
        """Test successful single tag push with session propagation."""
        # Mock authentication
        mock_get_auth.return_value = {"username": "AWS", "password": "test-password"}

        mock_docker_client = MagicMock()
        mock_local_image = MagicMock()
        mock_session = MagicMock()
        mock_docker_client.api.push.return_value = [{"status": "Pushed"}]

        _push_single_tag(
            docker_client=mock_docker_client,
            local_image=mock_local_image,
            full_ecr_tag="repo:latest",
            console_url=ECR_CONSOLE_URL,
            region_name="us-west-2",
            max_retries=3,
            boto_session=mock_session,
        )

        # Verify the session was propagated to the auth helper
        mock_get_auth.assert_called_once_with("us-west-2", boto_session=mock_session)

    @mock.patch("libera_utils.aws.ecr_upload._get_fresh_ecr_auth")
    def test_push_single_tag_with_errors_in_logs(self, mock_get_auth):
        """Test push with error messages in logs."""
        mock_get_auth.return_value = {"username": "AWS", "password": "test-password"}

        mock_docker_client = MagicMock()
        mock_local_image = MagicMock()

        # Mock push logs with errors
        mock_docker_client.api.push.return_value = [{"status": "Pushing"}, {"error": "Authentication failed"}]

        with pytest.raises(ValueError, match="Push errors"):
            _push_single_tag(
                docker_client=mock_docker_client,
                local_image=mock_local_image,
                full_ecr_tag="123456789.dkr.ecr.us-west-2.amazonaws.com/test-repo:latest",
                console_url=ECR_CONSOLE_URL,
                region_name="us-west-2",
                max_retries=1,
            )

    @mock.patch("libera_utils.aws.ecr_upload._get_fresh_ecr_auth")
    def test_push_single_tag_with_retries(self, mock_get_auth):
        """Test push with retry logic."""
        mock_get_auth.return_value = {"username": "AWS", "password": "test-password"}

        mock_docker_client = MagicMock()
        mock_local_image = MagicMock()

        # First call fails, second succeeds
        mock_docker_client.api.push.side_effect = [docker.errors.APIError("Network error"), [{"status": "Pushed"}]]

        _push_single_tag(
            docker_client=mock_docker_client,
            local_image=mock_local_image,
            full_ecr_tag="123456789.dkr.ecr.us-west-2.amazonaws.com/test-repo:latest",
            console_url=ECR_CONSOLE_URL,
            region_name="us-west-2",
            max_retries=2,
        )

        # Should be called twice (one failure, one success)
        assert mock_docker_client.api.push.call_count == 2
        assert mock_get_auth.call_count == 2  # Fresh auth for each attempt

    @mock.patch("libera_utils.aws.ecr_upload._get_fresh_ecr_auth")
    def test_push_single_tag_does_not_retry_existing_tag(self, mock_get_auth):
        """ECR's refusal of an existing immutable tag is raised on the first attempt, not retried."""
        mock_get_auth.return_value = {"username": "AWS", "password": "test-password"}

        mock_docker_client = MagicMock()
        mock_docker_client.api.push.return_value = [{"error": ECR_TAG_EXISTS_ERRORS[0]}]

        with pytest.raises(ImageTagAlreadyExistsError):
            _push_single_tag(
                docker_client=mock_docker_client,
                local_image=MagicMock(),
                full_ecr_tag=f"{ECR_REPOSITORY}:1.2.3",
                console_url=ECR_CONSOLE_URL,
                region_name="us-west-2",
                max_retries=2,
            )

        assert mock_docker_client.api.push.call_count == 1
        assert mock_get_auth.call_count == 1


class TestProcessPushLogs:
    """Test the _process_push_logs stream processor."""

    def test_returns_digest_and_suppresses_progress(self, caplog):
        """A realistic push stream returns the aux digest without emitting per-progress-tick log lines."""
        # A representative stream: an intro status, many high-frequency progress ticks, layer terminal states,
        # the terminal digest status line, and the aux event carrying the digest.
        push_logs = [
            {"status": "The push refers to repository [123.dkr.ecr.us-west-2.amazonaws.com/repo]"},
            {"status": "Preparing", "progressDetail": {}, "id": "layer1"},
            {"status": "Pushing", "progressDetail": {"current": 1, "total": 10}, "progress": "[==> ]", "id": "layer1"},
            {"status": "Pushing", "progressDetail": {"current": 9, "total": 10}, "progress": "[===>]", "id": "layer1"},
            {"status": "Pushed", "progressDetail": {}, "id": "layer1"},
            {"status": "Layer already exists", "progressDetail": {}, "id": "layer2"},
            {"status": "1.2.3: digest: sha256:deadbeef size: 1234"},
            {"aux": {"Tag": "1.2.3", "Digest": "sha256:deadbeef", "Size": 1234}},
        ]

        with caplog.at_level("DEBUG", logger="libera_utils.aws.ecr_upload"):
            digest = _process_push_logs(iter(push_logs), "repo:1.2.3", ECR_CONSOLE_URL)

        assert digest == "sha256:deadbeef"

        # No raw "Pushing" progress ticks are logged (the byte counters / progress bars are suppressed).
        assert not any("[==>" in record.message or "progress" in record.message.lower() for record in caplog.records)

        # A single INFO summary reports the layer counts and the digest.
        info_messages = [r.message for r in caplog.records if r.levelname == "INFO"]
        assert any(
            "1 layer(s) pushed" in m and "1 already existed" in m and "sha256:deadbeef" in m for m in info_messages
        )

    def test_returns_none_when_no_aux_digest(self):
        """When the stream carries no aux event, the digest is None (but processing still succeeds)."""
        push_logs = [{"status": "Pushed", "progressDetail": {}, "id": "layer1"}]
        assert _process_push_logs(iter(push_logs), "repo:latest", ECR_CONSOLE_URL) is None

    def test_raises_on_error_field(self):
        """An ``error`` field in the stream raises ValueError."""
        push_logs = [{"status": "Pushing"}, {"error": "Authentication failed"}]
        with pytest.raises(ValueError, match="Push errors"):
            _process_push_logs(iter(push_logs), "repo:latest", ECR_CONSOLE_URL)

    def test_raises_on_error_detail_field(self):
        """An ``errorDetail`` field (without a top-level ``error``) also raises ValueError."""
        push_logs = [{"errorDetail": {"message": "denied: not authorized"}}]
        with pytest.raises(ValueError, match="denied: not authorized") as excinfo:
            _process_push_logs(iter(push_logs), "repo:latest", ECR_CONSOLE_URL)
        assert not isinstance(excinfo.value, ImageTagAlreadyExistsError)

    @pytest.mark.parametrize("ecr_error", ECR_TAG_EXISTS_ERRORS)
    @pytest.mark.parametrize(
        "make_event",
        [lambda message: {"error": message}, lambda message: {"errorDetail": {"message": message}}],
        ids=["error", "errorDetail"],
    )
    def test_raises_tag_already_exists(self, ecr_error, make_event):
        """ECR's refusal of an existing immutable tag raises ImageTagAlreadyExistsError naming repository and tag."""
        push_logs = [{"status": "Layer already exists", "progressDetail": {}, "id": "layer1"}, make_event(ecr_error)]

        with pytest.raises(ImageTagAlreadyExistsError) as excinfo:
            _process_push_logs(iter(push_logs), f"{ECR_REPOSITORY}:1.2.3", ECR_CONSOLE_URL)

        message = str(excinfo.value)
        assert f"Tag '1.2.3' is already in use in ECR repository '{ECR_REPOSITORY}'" in message
        assert ECR_CONSOLE_URL in message
        assert "new version tag" in message
        assert ecr_error in message


@pytest.mark.parametrize(
    ("ecr_tags", "expected_tags"),
    [
        (None, ["latest"]),
        (["latest"], ["latest"]),
        (["latest", "v1.0"], ["v1.0", "latest"]),
        (["v1.1", "latest", "v1.0"], ["v1.1", "v1.0", "latest"]),
    ],
)
@mock_aws
@mock.patch("docker.from_env")
@mock.patch("libera_utils.aws.ecr_upload._push_single_tag")
def test_push_image_to_ecr(mock_push_single_tag, mock_docker_from_env, ecr_tags, expected_tags, make_ecr_repository):
    """Test the push_image_to_ecr function."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2")
    # Mock Docker client and image
    mock_docker_client = MagicMock()
    mock_local_image = MagicMock()
    mock_docker_client.images.get.return_value = mock_local_image
    mock_docker_from_env.return_value = mock_docker_client

    # The account id is derived from the session (moto returns 123456789012). region_name is passed explicitly
    # because the test environment has no configured region (the derive-from-session path is covered elsewhere).
    push_image_to_ecr(
        "test-image",
        "latest",
        ProcessingStepIdentifier.l1b_rad,
        ecr_image_tags=ecr_tags,
        ignore_docker_config=True,
        region_name="us-west-2",
    )

    # Verify Docker client setup
    mock_docker_from_env.assert_called_once()
    mock_docker_client.images.get.assert_called_once_with("test-image:latest")

    # Version tags are pushed in the order given, then "latest"
    pushed_tags = [call.kwargs["full_ecr_tag"].rpartition(":")[2] for call in mock_push_single_tag.call_args_list]
    assert pushed_tags == expected_tags


@mock_aws
@mock.patch("docker.from_env")
@mock.patch("libera_utils.aws.ecr_upload._push_single_tag")
def test_push_image_to_ecr_refused_version_leaves_latest(
    mock_push_single_tag, mock_docker_from_env, make_ecr_repository
):
    """A refused version tag stops the push before "latest" moves to the new image."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2")
    mock_docker_client = MagicMock()
    mock_docker_client.images.get.return_value = MagicMock()
    mock_docker_from_env.return_value = mock_docker_client

    mock_push_single_tag.side_effect = ImageTagAlreadyExistsError("refused")

    with pytest.raises(ImageTagAlreadyExistsError):
        push_image_to_ecr(
            "test-image",
            "1.2.3",
            ProcessingStepIdentifier.l1b_rad,
            ecr_image_tags=["latest", "1.2.3"],
            region_name="us-west-2",
        )

    mock_push_single_tag.assert_called_once()
    assert mock_push_single_tag.call_args.kwargs["full_ecr_tag"].endswith(":1.2.3")


@mock_aws
@mock.patch("docker.from_env")
@mock.patch("libera_utils.aws.ecr_upload._push_single_tag")
def test_push_image_to_ecr_returns_digest_mapping(mock_push_single_tag, mock_docker_from_env, make_ecr_repository):
    """push_image_to_ecr returns a {tag: digest} mapping built from each single-tag push."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2")
    mock_docker_client = MagicMock()
    mock_docker_client.images.get.return_value = MagicMock()
    mock_docker_from_env.return_value = mock_docker_client

    mock_push_single_tag.side_effect = ["sha256:aaa", "sha256:bbb"]

    result = push_image_to_ecr(
        "test-image",
        "latest",
        ProcessingStepIdentifier.l1b_rad,
        ecr_image_tags=["1.2.3", "latest"],
        region_name="us-west-2",
    )

    assert result == {"1.2.3": "sha256:aaa", "latest": "sha256:bbb"}


@mock_aws
@mock.patch("docker.from_env")
@mock.patch("libera_utils.aws.ecr_upload._push_single_tag")
def test_push_image_to_ecr_tag_in_image_name(mock_push_single_tag, mock_docker_from_env, make_ecr_repository):
    """push_image_to_ecr looks up the right local image when the tag is part of the image name."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2")
    mock_docker_client = MagicMock()
    mock_docker_client.images.get.return_value = MagicMock()
    mock_docker_from_env.return_value = mock_docker_client

    push_image_to_ecr(
        "test-image:1.2.3",
        None,
        ProcessingStepIdentifier.l1b_rad,
        ecr_image_tags=["1.2.3"],
        region_name="us-west-2",
    )

    mock_docker_client.images.get.assert_called_once_with("test-image:1.2.3")


@mock_aws
@mock.patch("docker.from_env")
def test_push_image_to_ecr_image_not_found(mock_docker_from_env):
    """Test push_image_to_ecr when local image is not found."""
    mock_docker_client = MagicMock()
    mock_docker_client.images.get.side_effect = docker.errors.ImageNotFound("Image not found")
    mock_docker_from_env.return_value = mock_docker_client

    with pytest.raises(ValueError, match="Local image not found: test-image:latest"):
        push_image_to_ecr("test-image", "latest", ProcessingStepIdentifier.l1b_rad, region_name="us-west-2")


@mock_aws
def test_push_image_to_ecr_invalid_processing_step():
    """Test push_image_to_ecr with an invalid processing step that has no ECR name."""
    # Create a mock processing step that returns None for ecr_name
    with mock.patch.object(ProcessingStepIdentifier, "ecr_name", None):
        processing_step = ProcessingStepIdentifier.l1b_rad

        with pytest.raises(ValueError, match="Unable to determine ECR repository name"):
            push_image_to_ecr("test-image", "latest", processing_step, region_name="us-west-2")


@mock_aws
@mock.patch("docker.from_env")
@mock.patch("libera_utils.aws.ecr_upload._push_single_tag")
def test_push_image_to_ecr_partial_failure(mock_push_single_tag, mock_docker_from_env, make_ecr_repository):
    """Test push_image_to_ecr when one tag succeeds and another fails."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2")
    mock_docker_client = MagicMock()
    mock_local_image = MagicMock()
    mock_docker_client.images.get.return_value = mock_local_image
    mock_docker_from_env.return_value = mock_docker_client

    # First call succeeds, second fails
    mock_push_single_tag.side_effect = [None, Exception("Push failed")]

    with pytest.raises(Exception, match="Push failed"):
        push_image_to_ecr(
            "test-image",
            "latest",
            ProcessingStepIdentifier.l1b_rad,
            ecr_image_tags=["v1.0", "latest"],
            region_name="us-west-2",
        )

    # Should have attempted both pushes
    assert mock_push_single_tag.call_count == 2


class TestExistingVersionTags:
    """Test the _existing_version_tags check against a mocked ECR repository."""

    @mock_aws
    def test_returns_empty_when_no_tag_exists(self, make_ecr_repository):
        make_ecr_repository("l1b-rad-docker-repo", "us-west-2")
        session = boto3.Session()
        assert _existing_version_tags(session, "us-west-2", "l1b-rad-docker-repo", ["1.2.3", "latest"]) == []

    @mock_aws
    def test_returns_existing_tags_in_request_order(self, make_ecr_repository):
        make_ecr_repository("l1b-rad-docker-repo", "us-west-2", ("1.2", "1.2.3"))
        session = boto3.Session()
        existing = _existing_version_tags(session, "us-west-2", "l1b-rad-docker-repo", ["1.2.3", "1.3", "1.2"])
        assert existing == ["1.2.3", "1.2"]

    @mock_aws
    def test_never_checks_latest(self, make_ecr_repository):
        """``latest`` is not reported even when it exists, and a latest-only request makes no ECR call at all."""
        make_ecr_repository("l1b-rad-docker-repo", "us-west-2", ("latest",))
        session = boto3.Session()
        assert _existing_version_tags(session, "us-west-2", "l1b-rad-docker-repo", ["latest"]) == []
        # No repository by this name exists, so any call would raise RepositoryNotFoundException.
        assert _existing_version_tags(session, "us-west-2", "no-such-repo", ["latest"]) == []

    @mock_aws
    def test_missing_repository_raises(self):
        session = boto3.Session()
        with pytest.raises(ClientError) as excinfo:
            _existing_version_tags(session, "us-west-2", "no-such-repo", ["1.2.3"])
        assert excinfo.value.response["Error"]["Code"] == "RepositoryNotFoundException"

    def test_denied_check_raises_and_logs(self, caplog):
        """A session without ecr:DescribeImages fails the check rather than pushing unchecked."""
        session = MagicMock()
        session.client.return_value.describe_images.side_effect = ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}}, "DescribeImages"
        )
        with caplog.at_level("ERROR", logger="libera_utils.aws.ecr_upload"):
            with pytest.raises(ClientError, match="not authorized"):
                _existing_version_tags(session, "us-west-2", "l1b-rad-docker-repo", ["1.2.3"])
        assert any("ecr:DescribeImages" in record.message for record in caplog.records)


@mock_aws
@mock.patch("docker.from_env")
@mock.patch("libera_utils.aws.ecr_upload._push_single_tag")
def test_push_image_to_ecr_existing_tags_push_nothing(mock_push_single_tag, mock_docker_from_env, make_ecr_repository):
    """When any requested version tag already exists, every one that does is named and nothing is pushed."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2", ("1.2.3", "1.2"))
    mock_docker_client = MagicMock()
    mock_docker_client.images.get.return_value = MagicMock()
    mock_docker_from_env.return_value = mock_docker_client

    with pytest.raises(ImageTagAlreadyExistsError) as excinfo:
        push_image_to_ecr(
            "test-image",
            "1.3.0",
            ProcessingStepIdentifier.l1b_rad,
            ecr_image_tags=["latest", "1.3.0", "1.2.3", "1.2"],
            region_name="us-west-2",
        )

    message = str(excinfo.value)
    assert f"Tags '1.2.3', '1.2' are already in use in ECR repository '{ECR_REPOSITORY}'" in message
    assert "'1.3.0'" not in message
    assert ECR_CONSOLE_URL in message
    assert "No tags were pushed." in message
    mock_push_single_tag.assert_not_called()


@mock_aws
@mock.patch("docker.from_env")
@mock.patch("libera_utils.aws.ecr_upload._push_single_tag")
def test_push_image_to_ecr_existing_latest_does_not_block(
    mock_push_single_tag, mock_docker_from_env, make_ecr_repository
):
    """An existing ``latest`` is pushed again alongside a new version tag."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2", ("latest",))
    mock_docker_client = MagicMock()
    mock_docker_client.images.get.return_value = MagicMock()
    mock_docker_from_env.return_value = mock_docker_client

    push_image_to_ecr(
        "test-image",
        "2.0",
        ProcessingStepIdentifier.l1b_rad,
        ecr_image_tags=["latest", "2.0"],
        region_name="us-west-2",
    )

    pushed_tags = [call.kwargs["full_ecr_tag"].rpartition(":")[2] for call in mock_push_single_tag.call_args_list]
    assert pushed_tags == ["2.0", "latest"]


@set_initial_no_auth_action_count(2)
@mock_aws
def test_a_refused_authorization_token_is_logged_without_a_trace(caplog):
    """The refusal propagates to the CLI's dispatch, which prints one message, so no stack trace is logged here."""
    # moto enforces IAM after the first two calls (the user and its key), so ECR refuses a user with no policy. moto's
    # refusal code is "403", not ECR's AccessDeniedException, so this checks only the logging; the CLI's translation
    # of a refusal is covered by test_cli.py.
    iam = boto3.client("iam", region_name="us-west-2")
    iam.create_user(UserName="no-ecr")
    key = iam.create_access_key(UserName="no-ecr")["AccessKey"]
    session = boto3.Session(
        aws_access_key_id=key["AccessKeyId"], aws_secret_access_key=key["SecretAccessKey"], region_name="us-west-2"
    )

    with caplog.at_level("DEBUG", logger="libera_utils.aws.ecr_upload"), pytest.raises(ClientError):
        ecr_upload._get_fresh_ecr_auth("us-west-2", boto_session=session)

    assert "Error obtaining ECR authorization token" in caplog.text
    assert all(record.exc_info is None and record.stack_info is None for record in caplog.records)
    assert "Traceback" not in caplog.text


@mock_aws
def test_a_failed_tag_push_is_logged_without_a_trace(caplog, make_ecr_repository):
    """A push the loop cannot finish propagates to the CLI's dispatch, so no stack trace is logged here."""
    make_ecr_repository("l1b-rad-docker-repo", "us-west-2")
    refusal = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "GetAuthorizationToken")

    # moto has no Docker, so only the Docker client and the push of a tag through it are stubbed.
    with (
        mock.patch("docker.from_env"),
        mock.patch("libera_utils.aws.ecr_upload._push_single_tag", side_effect=refusal),
        caplog.at_level("DEBUG", logger="libera_utils.aws.ecr_upload"),
        pytest.raises(ClientError),
    ):
        ecr_upload.push_image_to_ecr(
            "my-image", "1.0", ProcessingStepIdentifier.l1b_rad, ecr_image_tags=["1.0"], region_name="us-west-2"
        )

    (failure,) = [record for record in caplog.records if record.getMessage().startswith("Failed to push tag 1.0")]
    assert failure.exc_info is None
    assert failure.stack_info is None
    assert "Traceback" not in caplog.text
