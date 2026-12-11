"""Tests for cli module"""

import argparse
from pathlib import Path

import pytest

from libera_utils import cli, kernel_maker
from libera_utils.aws import algorithm_registration, ecr_upload, l1a_join, s3_utilities
from libera_utils.aws import manual_processing as mp
from libera_utils.footprint_matching import footprint_match_algorithm
from libera_utils.l1a import l1a_algorithm
from libera_utils.scene_identification import scene_id_algorithm


@pytest.mark.parametrize(("cli_args", "parsed"), [(["--version"], argparse.Namespace(func=cli.print_version_info))])
def test_parse_cli_args(cli_args, parsed):
    """
    Test that cli args are parsed properly
    """
    print(f"CLI ARGS \n{cli_args}\n")
    print(f"Parsed args: {parsed} \n")
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    ("cli_args", "parsed"),
    [
        (
            ["make-kernel", "jpss", "file.manifest"],
            argparse.Namespace(
                func=kernel_maker.jpss_kernel_cli_handler,
                input_manifest="file.manifest",
                verbose=False,
            ),
        ),
        (
            ["make-kernel", "azel", "file.manifest", "--verbose"],
            argparse.Namespace(
                func=kernel_maker.azel_kernel_cli_handler,
                input_manifest="file.manifest",
                verbose=True,
            ),
        ),
    ],
)
def test_make_kernel_parse_cli_args(cli_args, parsed):
    """
    Test that cli args are parsed properly
    """
    print(f"CLI ARGS \n{cli_args}\n")
    print(f"Parsed args: {parsed} \n")
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    ("cli_args", "parsed"),
    [
        (
            ["scene-id", "file.manifest"],
            argparse.Namespace(
                func=scene_id_algorithm.scene_id_cli_handler,
                manifest="file.manifest",
                processing_step_id=None,
            ),
        ),
    ],
)
def test_scene_id_parse_cli_args(cli_args, parsed):
    """
    Test that scene-id cli args are parsed properly
    """
    print(f"CLI ARGS \n{cli_args}\n")
    print(f"Parsed args: {parsed} \n")
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    ("cli_args", "parsed"),
    [
        (
            ["step-function-trigger", "l2-cf-cam", "2030-01-01"],
            argparse.Namespace(
                func=mp.step_function_trigger_cli_handler,
                algorithm_name="l2-cf-cam",
                applicable_day="2030-01-01",
                status=None,
                yes=False,
                verify=False,
                wait_time=None,
                profile=None,
            ),
        ),
        (
            ["step-function-trigger", "l1b-rad", "2030-01-01"],
            argparse.Namespace(
                func=mp.step_function_trigger_cli_handler,
                algorithm_name="l1b-rad",
                applicable_day="2030-01-01",
                status=None,
                yes=False,
                verify=False,
                wait_time=None,
                profile=None,
            ),
        ),
        (
            [
                "step-function-trigger",
                "l2-unf-rad-cam",
                "2030-01-01",
                "--verify",
                "--wait-time=5",
                "--profile=test-profile",
            ],
            argparse.Namespace(
                func=mp.step_function_trigger_cli_handler,
                algorithm_name="l2-unf-rad-cam",
                applicable_day="2030-01-01",
                status=None,
                yes=False,
                verify=True,
                wait_time=5,
                profile="test-profile",
            ),
        ),
        (
            ["step-function-trigger", "l2-cf-cam", "2030-01-01", "-y"],
            argparse.Namespace(
                func=mp.step_function_trigger_cli_handler,
                algorithm_name="l2-cf-cam",
                applicable_day="2030-01-01",
                status=None,
                yes=True,
                verify=False,
                wait_time=None,
                profile=None,
            ),
        ),
        (
            ["step-function-trigger", "--status", "01KB8Z5W7Q2R3S4T5V6W7X8Y9Z", "--wait-time=600"],
            argparse.Namespace(
                func=mp.step_function_trigger_cli_handler,
                algorithm_name=None,
                applicable_day=None,
                status="01KB8Z5W7Q2R3S4T5V6W7X8Y9Z",
                yes=False,
                verify=False,
                wait_time=600,
                profile=None,
            ),
        ),
    ],
)
def test_step_function_trigger_parse_cli_args(cli_args, parsed):
    """
    Test that cli args are parsed properly
    """
    print(f"CLI ARGS \n{cli_args}\n")
    print(f"Parsed args: {parsed} \n")
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    ("cli_args", "parsed"),
    [
        (
            ["manual-processing", "--applicable-dates", "2026-11-23", "--start-steps", "l1b-cam"],
            argparse.Namespace(
                func=mp.manual_processing_cli_handler,
                applicable_dates=["2026-11-23"],
                start_date=None,
                status=None,
                end_date=None,
                start_steps=["l1b-cam"],
                process_downstream=False,
                run_config=None,
                campaign=None,
                yes=False,
                verify=False,
                wait_time=None,
                profile=None,
            ),
        ),
        (
            [
                "manual-processing",
                "--start-date=2026-11-22",
                "--end-date=2026-11-23",
                "--start-steps",
                "l1b-rad",
                "l1b-cam",
                "--process-downstream",
                "--run-config=pins.json",
                "--campaign=l1b-november",
                "-y",
                "--verify",
                "--wait-time=10",
                "--profile=test-profile",
            ],
            argparse.Namespace(
                func=mp.manual_processing_cli_handler,
                applicable_dates=None,
                start_date="2026-11-22",
                status=None,
                end_date="2026-11-23",
                start_steps=["l1b-rad", "l1b-cam"],
                process_downstream=True,
                run_config="pins.json",
                campaign="l1b-november",
                yes=True,
                verify=True,
                wait_time=10,
                profile="test-profile",
            ),
        ),
    ],
)
def test_manual_processing_parse_cli_args(cli_args, parsed):
    """
    Test that manual-processing cli args are parsed properly
    """
    print(f"CLI ARGS \n{cli_args}\n")
    print(f"Parsed args: {parsed} \n")
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    ("cli_args", "parsed"),
    [
        (
            ["manual-processing", "--status", "01KB8Z5W7Q2R3S4T5V6W7X8Y9Z"],
            argparse.Namespace(
                func=mp.manual_processing_cli_handler,
                applicable_dates=None,
                start_date=None,
                status="01KB8Z5W7Q2R3S4T5V6W7X8Y9Z",
                end_date=None,
                start_steps=None,
                process_downstream=False,
                run_config=None,
                campaign=None,
                yes=False,
                verify=False,
                wait_time=None,
                profile=None,
            ),
        ),
        (
            [
                "manual-processing",
                "--status",
                "01KB8Z5W7Q2R3S4T5V6W7X8Y9Z",
                "--wait-time=600",
                "--profile=test-profile",
            ],
            argparse.Namespace(
                func=mp.manual_processing_cli_handler,
                applicable_dates=None,
                start_date=None,
                status="01KB8Z5W7Q2R3S4T5V6W7X8Y9Z",
                end_date=None,
                start_steps=None,
                process_downstream=False,
                run_config=None,
                campaign=None,
                yes=False,
                verify=False,
                wait_time=600,
                profile="test-profile",
            ),
        ),
    ],
)
def test_manual_processing_status_parse_cli_args(cli_args, parsed):
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    ("cli_args", "parsed"),
    [
        (
            ["ecr-upload", "l1b-rad", "test-image"],
            argparse.Namespace(
                func=ecr_upload.ecr_upload_cli_handler,
                algorithm_name="l1b-rad",
                image_name="test-image",
                image_tag=None,
                ecr_tags=None,
                ignore_docker_config=False,
                verbose=False,
                verify=False,
                timeout=algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS,
                profile=None,
            ),
        ),
        (
            ["ecr-upload", "l1b-rad", "test-image:tag1.2"],
            argparse.Namespace(
                func=ecr_upload.ecr_upload_cli_handler,
                algorithm_name="l1b-rad",
                image_name="test-image:tag1.2",
                image_tag=None,
                ecr_tags=None,
                ignore_docker_config=False,
                verbose=False,
                verify=False,
                timeout=algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS,
                profile=None,
            ),
        ),
        (
            ["ecr-upload", "l1b-rad", "test-image", "--ignore-docker-config", "--image-tag", "tag1.2"],
            argparse.Namespace(
                func=ecr_upload.ecr_upload_cli_handler,
                algorithm_name="l1b-rad",
                image_name="test-image",
                image_tag="tag1.2",
                ecr_tags=None,
                ignore_docker_config=True,
                verbose=False,
                verify=False,
                timeout=algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS,
                profile=None,
            ),
        ),
        (
            ["ecr-upload", "l1b-rad", "test-image", "--image-tag=latest"],
            argparse.Namespace(
                func=ecr_upload.ecr_upload_cli_handler,
                image_name="test-image",
                algorithm_name="l1b-rad",
                image_tag="latest",
                ecr_tags=None,
                ignore_docker_config=False,
                verbose=False,
                verify=False,
                timeout=algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS,
                profile=None,
            ),
        ),
        (
            ["ecr-upload", "l1b-rad", "test-image", "--ecr-tags", "latest", "tag2", "--profile", "test-profile"],
            argparse.Namespace(
                func=ecr_upload.ecr_upload_cli_handler,
                algorithm_name="l1b-rad",
                image_name="test-image",
                image_tag=None,
                ecr_tags=["latest", "tag2"],
                ignore_docker_config=False,
                verbose=False,
                verify=False,
                timeout=algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS,
                profile="test-profile",
            ),
        ),
        (
            ["ecr-upload", "l1b-rad", "test-image", "-v", "--verify"],
            argparse.Namespace(
                func=ecr_upload.ecr_upload_cli_handler,
                algorithm_name="l1b-rad",
                image_name="test-image",
                image_tag=None,
                ecr_tags=None,
                ignore_docker_config=False,
                verbose=True,
                verify=True,
                timeout=algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS,
                profile=None,
            ),
        ),
    ],
)
def test_ecr_upload_cli_args(cli_args, parsed):
    """
    Test that cli args are parsed properly
    """
    print(f"CLI ARGS \n{cli_args}\n")
    print(f"Parsed args: {parsed} \n")
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    ("cli_args", "parsed"),
    [
        (
            ["register-algorithm-image", "l1b-rad", "1.2.3"],
            argparse.Namespace(
                func=algorithm_registration.register_algorithm_image_cli_handler,
                algorithm_name="l1b-rad",
                algorithm_version="1.2.3",
                image_digest=None,
                verify=False,
                timeout=algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS,
                profile=None,
            ),
        ),
        (
            [
                "register-algorithm-image",
                "l1b-cam",
                "2.0.0",
                "--image-digest",
                "sha256:abc",
                "--verify",
                "--timeout",
                "60",
                "--profile",
                "test-profile",
            ],
            argparse.Namespace(
                func=algorithm_registration.register_algorithm_image_cli_handler,
                algorithm_name="l1b-cam",
                algorithm_version="2.0.0",
                image_digest="sha256:abc",
                verify=True,
                timeout=60.0,
                profile="test-profile",
            ),
        ),
    ],
)
def test_register_algorithm_image_cli_args(cli_args, parsed):
    """
    Test that cli args are parsed properly
    """
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    ("cli_args", "parsed"),
    [
        (
            ["s3-utils", "put", "some/file/path.nc"],
            argparse.Namespace(
                func=s3_utilities.s3_put_cli_handler,
                file_paths=["some/file/path.nc"],
                profile=None,
                verify=False,
                timeout=s3_utilities.DEFAULT_VERIFY_TIMEOUT_SECONDS,
            ),
        ),
        (
            ["s3-utils", "put", "some/file/path.nc", "another/file/path.nc"],
            argparse.Namespace(
                func=s3_utilities.s3_put_cli_handler,
                file_paths=["some/file/path.nc", "another/file/path.nc"],
                profile=None,
                verify=False,
                timeout=s3_utilities.DEFAULT_VERIFY_TIMEOUT_SECONDS,
            ),
        ),
        (
            ["s3-utils", "put", "some/file/path.nc", "--verify", "--timeout", "60"],
            argparse.Namespace(
                func=s3_utilities.s3_put_cli_handler,
                file_paths=["some/file/path.nc"],
                profile=None,
                verify=True,
                timeout=60.0,
            ),
        ),
        (
            ["s3-utils", "--profile=test", "put", "some/file/path.nc"],
            argparse.Namespace(
                func=s3_utilities.s3_put_cli_handler,
                file_paths=["some/file/path.nc"],
                profile="test",
                verify=False,
                timeout=s3_utilities.DEFAULT_VERIFY_TIMEOUT_SECONDS,
            ),
        ),
        (
            ["s3-utils", "ls", "CAM"],
            argparse.Namespace(func=s3_utilities.s3_list_cli_handler, product_name="CAM", profile=None),
        ),
        (
            ["s3-utils", "--profile=test", "ls", "CAM"],
            argparse.Namespace(func=s3_utilities.s3_list_cli_handler, product_name="CAM", profile="test"),
        ),
        (
            ["s3-utils", "cp", "s3://somebucket/with/file/path.nc", "."],
            argparse.Namespace(
                func=s3_utilities.s3_copy_cli_handler,
                source_path="s3://somebucket/with/file/path.nc",
                dest_path=".",
                delete=False,
                profile=None,
            ),
        ),
        (
            [
                "s3-utils",
                "--profile=test-profile",
                "cp",
                "s3://somebucket/with/file/path.nc",
                "some/local/path.nc",
                "--delete",
            ],
            argparse.Namespace(
                func=s3_utilities.s3_copy_cli_handler,
                source_path="s3://somebucket/with/file/path.nc",
                dest_path="some/local/path.nc",
                delete=True,
                profile="test-profile",
            ),
        ),
    ],
)
def test_s3_utils_parse_cli_args(cli_args, parsed):
    print(f"CLI ARGS \n{cli_args}\n")
    print(f"Parsed args: {parsed} \n")
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    ("cli_args", "parsed"),
    [
        (
            ["l1a-processing", "2026-07-12", "--apid", "1057"],
            argparse.Namespace(
                func=l1a_join.l1a_processing_cli_handler,
                applicable_date="2026-07-12",
                apid=1057,
                force=False,
                ground_data=False,
                reason=None,
                profile=None,
            ),
        ),
        (
            [
                "l1a-processing",
                "2026-07-01",
                "--apid=1035",
                "--force",
                "--ground-data",
                "--reason=DITL2 backfill",
                "--profile=test-profile",
            ],
            argparse.Namespace(
                func=l1a_join.l1a_processing_cli_handler,
                applicable_date="2026-07-01",
                apid=1035,
                force=True,
                ground_data=True,
                reason="DITL2 backfill",
                profile="test-profile",
            ),
        ),
    ],
)
def test_l1a_processing_parse_cli_args(cli_args, parsed):
    assert cli.parse_cli_args(cli_args) == parsed


@pytest.mark.parametrize(
    "cli_args",
    [
        ["s3-utils", "ls", "NOT-A-PRODUCT"],
        ["ecr-upload", "not-an-alg", "test-image"],
        ["step-function-trigger", "not-an-alg", "2030-01-01"],
        ["manual-processing", "--applicable-dates", "2026-06-01", "--start-steps", "not-a-step"],
        ["manual-processing", "--status", "01KB8Z5W7Q2R3S4T5V6W7X8Y9Z", "--applicable-dates", "2026-06-01"],
        ["manual-processing-status", "01KB8Z5W7Q2R3S4T5V6W7X8Y9Z"],
        ["manual-processing", "--applicable-dates", "2026-06-01", "--start-steps"],
        ["manual-processing", "--start-steps", "l1b-cam"],
        [
            "manual-processing",
            "--applicable-dates",
            "2026-06-01",
            "--start-date",
            "2026-06-01",
            "--start-steps",
            "l1b-cam",
        ],
        ["manual-processing", "2026-06-01", "--start-steps", "l1b-cam"],
        ["l1a-processing", "2026-07-12", "--apid", "4321"],
        ["l1a-processing", "2026-07-12", "--apid", "1013"],
        ["l1a-processing", "2026-07-12"],
        ["l1a-processing", "--apid", "1057"],
        ["l1a-processing", "2026-07-12", "2026-07-13", "--apid", "1057"],
    ],
)
def test_wrong_libera_ids(cli_args):
    with pytest.raises(SystemExit):
        cli.parse_cli_args(cli_args)


@pytest.mark.parametrize(
    ("command", "not_listed"),
    [
        (["ecr-upload", "-h"], "spice-jpss"),
        (["register-algorithm-image", "-h"], "spice-jpss"),
        (["manual-processing", "-h"], "spice-jpss"),
        (["step-function-trigger", "-h"], "l2-unf-rad-cam"),
        (["s3-utils", "ls", "-h"], "JPSS-SPK"),
    ],
)
def test_help_does_not_list_every_identifier(command, not_listed, capsys):
    """A step or product argument's help names its identifier type instead of listing every value."""
    with pytest.raises(SystemExit):
        cli.parse_cli_args(command)

    assert not_listed not in capsys.readouterr().out


@pytest.mark.parametrize("flag", [None, *[str(step) for step in scene_id_algorithm.RUNNER_CONFIGS]])
def test_scene_id_cli_dispatch(flag, monkeypatch):
    """``scene-id`` passes ``run_algorithm`` the manifest path and the ``--processing_step_id`` value, if any."""
    called_with = {}
    monkeypatch.setattr(
        scene_id_algorithm,
        "run_algorithm",
        lambda manifest_path, processing_step_id: called_with.update(
            manifest_path=manifest_path, processing_step_id=processing_step_id
        ),
    )
    argv = ["scene-id", "file.manifest"] + ([] if flag is None else ["--processing_step_id", flag])

    args = cli.parse_cli_args(argv)
    args.func(args)

    assert called_with == {"manifest_path": Path("file.manifest"), "processing_step_id": flag}


def test_scene_id_cli_rejects_a_step_that_is_not_scene_id(capsys):
    """``--processing_step_id`` accepts only the SCENE-ID processing steps."""
    with pytest.raises(SystemExit):
        cli.parse_cli_args(["scene-id", "file.manifest", "--processing_step_id", "aux-fmatch-cam"])

    stderr = capsys.readouterr().err
    assert "invalid choice: 'aux-fmatch-cam'" in stderr
    assert "aux-scene-id-cam" in stderr


@pytest.mark.parametrize("flag", [None, *[str(step) for step in footprint_match_algorithm.RUNNER_CONFIGS]])
def test_fmatch_cli_dispatch(flag, monkeypatch):
    """``fmatch`` passes ``run_algorithm`` the manifest path and the ``--processing_step_id`` value, if any."""
    called_with = {}
    monkeypatch.setattr(
        footprint_match_algorithm,
        "run_algorithm",
        lambda manifest_path, processing_step_id: called_with.update(
            manifest_path=manifest_path, processing_step_id=processing_step_id
        ),
    )
    argv = ["fmatch", "file.manifest"] + ([] if flag is None else ["--processing_step_id", flag])

    args = cli.parse_cli_args(argv)
    args.func(args)

    assert called_with == {"manifest_path": Path("file.manifest"), "processing_step_id": flag}


def test_fmatch_cli_rejects_a_step_that_is_not_fmatch(capsys):
    """``--processing_step_id`` accepts only the FMATCH processing steps."""
    with pytest.raises(SystemExit):
        cli.parse_cli_args(["fmatch", "file.manifest", "--processing_step_id", "aux-scene-id-cam"])

    stderr = capsys.readouterr().err
    assert "invalid choice: 'aux-scene-id-cam'" in stderr
    assert "aux-fmatch-cam" in stderr


@pytest.mark.parametrize("flag", [None, *[str(step) for step in l1a_algorithm.L1A_PROCESSING_STEPS]])
def test_l1a_cli_dispatch(flag, monkeypatch):
    """``l1a`` passes ``run_algorithm`` the manifest path and the ``--processing_step_id`` value, if any."""
    called_with = {}
    monkeypatch.setattr(
        l1a_algorithm,
        "run_algorithm",
        lambda manifest_path, processing_step_id: called_with.update(
            manifest_path=manifest_path, processing_step_id=processing_step_id
        ),
    )
    argv = ["l1a", "file.manifest"] + ([] if flag is None else ["--processing_step_id", flag])

    args = cli.parse_cli_args(argv)
    args.func(args)

    assert called_with == {"manifest_path": Path("file.manifest"), "processing_step_id": flag}


def test_l1a_cli_rejects_a_step_that_is_not_l1a(capsys):
    """``--processing_step_id`` accepts only the L1A processing steps."""
    with pytest.raises(SystemExit):
        cli.parse_cli_args(["l1a", "file.manifest", "--processing_step_id", "l1b-rad"])

    stderr = capsys.readouterr().err
    assert "invalid choice: 'l1b-rad'" in stderr
    assert "l1a-nom-hk" in stderr
