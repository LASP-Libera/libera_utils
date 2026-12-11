"""Module for the Libera SDC utilities CLI"""

import argparse
import sys

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from libera_utils import kernel_maker
from libera_utils.aws import algorithm_registration, ecr_upload, l1a_join, s3_utilities
from libera_utils.aws import manual_processing as mp
from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.footprint_matching import footprint_match_algorithm
from libera_utils.l1a import l1a_algorithm
from libera_utils.l1a.l1a_packet_configs import configured_apids
from libera_utils.scene_identification import scene_id_algorithm
from libera_utils.version import version as libera_utils_version

# The error codes AWS gives a call it refuses: AccessDenied from S3 and STS, AccessDeniedException from the JSON APIs
# (EventBridge, CloudWatch Logs, ECR, DynamoDB).
_ACCESS_DENIED_ERROR_CODES = ("AccessDenied", "AccessDeniedException")


def main(cli_args: list = None):
    """Main CLI entrypoint that runs the function inferred from the specified subcommand.

    A call AWS refuses, from any command, ends the CLI with one message naming the role the user is signed in as and
    the next step, and a non-zero exit status, rather than a traceback. Any other error is raised unchanged.

    Parameters
    ----------
    cli_args : list, optional
        The CLI arguments, without the program name. None reads them from ``sys.argv``.

    Raises
    ------
    SystemExit
        With the refusal message, when AWS refuses a call the command makes; and as ``argparse`` raises it for
        ``--help`` or an invalid argument.
    """
    args = parse_cli_args(cli_args)
    try:
        args.func(args)
    except Exception as err:
        refusal = _access_denied_error(err)
        if refusal is None:
            raise
        # Not every command takes --profile.
        sys.exit(_refusal_message(refusal, getattr(args, "profile", None)))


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
        role = mp.get_login_role(arn)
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


def print_version_info(*args):
    """Print CLI version information"""
    print(
        f"Libera SDC utilities CLI\n\tVersion {libera_utils_version()}"
        f"\n\tCopyright 2025 University of Colorado\n\tReleased under BSD3 license"  # TODO[LIBSDC-607]: Automate date?
    )


# pylint: disable=too-many-statements
def parse_cli_args(cli_args: list):
    """Parse CLI arguments

    Parameters
    ----------
    cli_args : list
        List of CLI arguments to parse

    Returns
    -------
    : argparse.Namespace
        Parsed arguments in a Namespace object
    """
    parser = argparse.ArgumentParser(prog="libera-utils", description="Libera SDC utilities CLI")
    parser.add_argument(
        "--version",
        action="store_const",
        dest="func",
        const=print_version_info,
        help="print current version of the CLI",
    )

    subparsers = parser.add_subparsers(description="sub-commands for libera-utils CLI")

    # ============
    # Kernel Maker
    # ============
    kernel_parser = subparsers.add_parser("make-kernel", help="generate SPICE kernels from a manifest file")
    kernel_subparsers = kernel_parser.add_subparsers(description="sub-commands for make-kernel sub-command")

    jpss_kernel_parser = kernel_subparsers.add_parser(
        "jpss", help="generate SPICE JPSS SPK/CK kernels from a manifest file"
    )
    jpss_kernel_parser.set_defaults(func=kernel_maker.jpss_kernel_cli_handler)
    jpss_kernel_parser.add_argument("input_manifest", type=str, help="path to input manifest file")
    jpss_kernel_parser.add_argument("-v", "--verbose", action="store_true", help="set DEBUG level logging output")

    azel_kernel_parser = kernel_subparsers.add_parser(
        "azel", help="generate SPICE Az/El CK kernels from a manifest file"
    )
    azel_kernel_parser.set_defaults(func=kernel_maker.azel_kernel_cli_handler)
    azel_kernel_parser.add_argument("input_manifest", type=str, help="path to input manifest file")
    azel_kernel_parser.add_argument("-v", "--verbose", action="store_true", help="set DEBUG level logging output")

    # ========
    # Scene ID
    # ========
    scene_id_parser = subparsers.add_parser(
        "scene-id",
        help="run the Libera SCENE-ID algorithm from a manifest file, writing the product of the processing step the "
        "manifest's configuration or --processing_step_id names",
    )
    scene_id_parser.set_defaults(func=scene_id_algorithm.scene_id_cli_handler)
    scene_id_parser.add_argument("manifest", type=str, help="path to the input manifest file")
    scene_id_parser.add_argument(
        "--processing_step_id",
        choices=[str(step) for step in scene_id_algorithm.RUNNER_CONFIGS],
        default=None,
        help="the SCENE-ID processing step to run; must match the input manifest's configuration processing_step_id "
        "when both are given",
    )

    # =========================
    # FOOTPRINT MATCHING (FMATCH)
    # =========================
    fmatch_parser = subparsers.add_parser(
        "fmatch",
        help="run the Libera FMATCH footprint-matching algorithm from a manifest file, writing the product of the "
        "processing step the manifest's configuration or --processing_step_id names",
    )
    fmatch_parser.set_defaults(func=footprint_match_algorithm.fmatch_cli_handler)
    fmatch_parser.add_argument("manifest", type=str, help="path to the input manifest file")
    fmatch_parser.add_argument(
        "--processing_step_id",
        choices=[str(step) for step in footprint_match_algorithm.RUNNER_CONFIGS],
        default=None,
        help="the FMATCH processing step to run; must match the input manifest's configuration processing_step_id "
        "when both are given",
    )

    # =============
    # L1A ALGORITHM
    # =============
    l1a_parser = subparsers.add_parser(
        "l1a",
        help="decode one day of an APID's L0 files into its L1A product from a manifest file, for the L1A processing "
        "step the manifest's configuration or --processing_step_id names",
    )
    l1a_parser.set_defaults(func=l1a_algorithm.l1a_cli_handler)
    l1a_parser.add_argument("manifest", type=str, help="path to the input manifest file")
    l1a_parser.add_argument(
        "--processing_step_id",
        choices=[str(step) for step in l1a_algorithm.L1A_PROCESSING_STEPS],
        default=None,
        help="the L1A processing step to run; must match the input manifest's configuration processing_step_id "
        "when both are given",
    )

    # ==============
    # AWS CLI TOOLS
    # ==============
    processing_steps = [f"{name}" for name in ProcessingStepIdentifier]
    dpis = [f"{name}" for name in DataProductIdentifier]

    # ==========
    # ECR UPLOAD
    # ==========
    ecr_upload_parser = subparsers.add_parser(
        "ecr-upload",
        help="Upload a docker image to the ECR repository for a specific algorithm and register its version(s)",
    )
    ecr_upload_parser.set_defaults(func=ecr_upload.ecr_upload_cli_handler)
    ecr_upload_parser.add_argument(
        "algorithm_name",
        type=str,
        choices=processing_steps,
        metavar="algorithm_name",
        help="Processing step ID (a ProcessingStepIdentifier value) whose ECR repository the image is in.",
    )
    ecr_upload_parser.add_argument(
        "image_name",
        type=str,
        help="Local image to upload, as `image-name:image-tag` (e.g. `my-image:1.2.3`). The tag is "
        "required; 'latest' is not assumed, so pass it explicitly if that is the image you mean.",
    )
    ecr_upload_parser.add_argument(
        "--image-tag",
        type=str,
        default=None,
        help="(DEPRECATED) The current tag of the local image that will be uploaded. Give the tag as part "
        "of the image name instead (e.g. `my-image:1.2.3`). If both are given, they must agree.",
    )
    ecr_upload_parser.add_argument(
        "--ecr-tags",
        type=str,
        nargs="+",
        help="List of tags to be used in the ECR for the uploaded image in the ECR "
        "(e.g. `--ecr_tags latest 1.3.4`) "
        "Note, latest is applied if this option is not set. If it is set, you must "
        "specify latest if you want it tagged as such in the ECR.",
    )
    ecr_upload_parser.add_argument(
        "--ignore-docker-config",
        action="store_true",
        help="Ignore the standard docker config.json to bypass the credential store",
    )
    ecr_upload_parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level console logging, including per-layer Docker push detail. Without this, "
        "console logging is at INFO (push start, a per-tag summary, and the resulting digest).",
    )
    ecr_upload_parser.add_argument(
        "--verify",
        action="store_true",
        help="After registering, block until each Batch job definition is confirmed created and its ECR image "
        "is confirmed present. Requires only read permissions.",
    )
    ecr_upload_parser.add_argument(
        "--timeout",
        type=float,
        default=algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS,
        help="Seconds to wait for registration verification when --verify is set. Default is "
        f"{algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS:.0f} (5 minutes).",
    )
    ecr_upload_parser.add_argument(
        "--profile",
        type=str,
        help="AWS profile to sign in with (ECR, EventBridge, Batch): an L2 developer's team-role profile, or an SDC "
        "developer's own profile. No role is assumed. If not set, the default profile is used. The AWS region is "
        "taken from this profile's configuration.",
    )

    # ============================
    # STEP FUNCTION MANUAL TRIGGER
    # ============================
    sfn_trigger_parser = subparsers.add_parser(
        "step-function-trigger",
        help="Request one processing step for one applicable date",
        description="manual-processing restricted to one processing step for one applicable date, without its "
        "downstream steps and with no --run-config or --campaign. It runs the same code and sends the same manual "
        "processing request, for any step, as the role you sign in with; the SDC runs an L2 team role's request only "
        "for a step the team owns. Input products must already be ingested into the SDC. With --status, looks up a "
        "request sent earlier instead.",
    )
    sfn_trigger_parser.set_defaults(func=mp.step_function_trigger_cli_handler)
    # Optional for argparse so that --status can stand alone; the handler requires both to send a request.
    sfn_trigger_parser.add_argument(
        "algorithm_name",
        type=str,
        nargs="?",
        choices=processing_steps,
        metavar="algorithm_name",
        help="Processing step ID (a ProcessingStepIdentifier value); from an L2 team role, a step your team owns. "
        "Required to send a request.",
    )
    sfn_trigger_parser.add_argument(
        "applicable_day",
        type=str,
        nargs="?",
        help="Day of data you want to run; required to send a request. Format of date: YYYY-MM-DD",
    )
    sfn_trigger_parser.add_argument(
        "--status",
        type=str,
        metavar="REQUEST_ID",
        help="Look up a request sent earlier, by the request id the command printed, instead of sending one: whether "
        "the SDC accepted or rejected it, its run and the run's Dagster UI link, whether it failed, and the products "
        "it has archived so far. Takes only --wait-time and --profile.",
    )
    sfn_trigger_parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Send the request without showing it and asking first. A script or CI job must pass it.",
    )
    sfn_trigger_parser.add_argument(
        "--verify",
        action="store_true",
        help="After sending the request, wait for the SDC's answer (rejected and why, or accepted and the id and "
        "Dagster UI link of the run it started), then for the products the run archives, up to --wait-time.",
    )
    sfn_trigger_parser.add_argument(
        "--wait-time",
        type=float,
        default=None,
        help="Maximum time in seconds to wait, with --verify for the SDC's answer and the products, with --status for "
        f"anything still missing. Default is {mp.DEFAULT_VERIFY_WAIT_SECONDS} with --verify, 0 (look once) with "
        "--status.",
    )
    sfn_trigger_parser.add_argument(
        "--profile",
        type=str,
        help="AWS profile to sign in with: an L2 developer's team-role profile, or an SDC developer's own profile. "
        "No role is assumed. If not set, the default profile is used.",
    )

    # ===========================
    # MANUAL PROCESSING
    # ===========================
    manual_processing_parser = subparsers.add_parser(
        "manual-processing",
        help="Request processing of one or more steps (and optionally their downstream steps) for one or more "
        "applicable dates",
        description="Request processing by sending a manual processing request to the SDC event bus, as the role you "
        "sign in with. The SDC runs an L2 team role's request only for steps the team owns, and any other sign-in's "
        "for any steps, from its processing DAG, one run per date. Input products must already be ingested into the "
        "SDC. With --status, looks up a request sent earlier instead.",
    )
    manual_processing_parser.set_defaults(func=mp.manual_processing_cli_handler)
    # One of these is required: the dates of a new request, or --status to look up an earlier one.
    dates_group = manual_processing_parser.add_mutually_exclusive_group(required=True)
    dates_group.add_argument(
        "--applicable-dates",
        type=str,
        nargs="+",
        metavar="DATE",
        help="One or more applicable dates to process, one run per date. Format: YYYY-MM-DD",
    )
    dates_group.add_argument(
        "--start-date",
        type=str,
        help="First applicable date of a range to process, with --end-date. Format: YYYY-MM-DD",
    )
    dates_group.add_argument(
        "--status",
        type=str,
        metavar="REQUEST_ID",
        help="Look up a request sent earlier, by the request id the command printed, instead of sending one: whether "
        "the SDC accepted or rejected it, its runs and their Dagster UI links, any that failed, and the products its "
        "runs have archived so far. Takes only --wait-time and --profile.",
    )
    manual_processing_parser.add_argument(
        "--end-date",
        type=str,
        help="Last applicable date (included) of a range to process, with --start-date. Format: YYYY-MM-DD",
    )
    manual_processing_parser.add_argument(
        "--start-steps",
        type=str,
        nargs="+",
        choices=processing_steps,
        metavar="STEP",
        help="Processing step IDs (ProcessingStepIdentifier values) to run; required to send a request. From an L2 "
        "team role, all owned by your team.",
    )
    manual_processing_parser.add_argument(
        "--process-downstream",
        action="store_true",
        help="Also run every step downstream of the start steps. By default only the start steps run.",
    )
    manual_processing_parser.add_argument(
        "--run-config",
        type=str,
        help="Version pins, as a JSON object or the path to a JSON file holding one: one entry per pinned step, e.g. "
        '\'{"l2-cf-cam": {"algorithm_version": "==1.4.0", "input_version_specs": {"RAD-4CH": "==3.1.0"}}}\'. '
        'Steps left out use the versions the processing DAG gives them. An L1A step may also set "force": true, to '
        "write its product from the L0 present, skipping its day coverage check.",
    )
    manual_processing_parser.add_argument(
        "--campaign",
        type=str,
        help="Label put on every run the request starts (one per date), tying a multi-day request's runs together. "
        "Default: manual-requests-<current UTC time>.",
    )
    manual_processing_parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Send the request without showing it and asking first. A script or CI job must pass it.",
    )
    manual_processing_parser.add_argument(
        "--verify",
        action="store_true",
        help="After sending the request, wait for the SDC's answer (rejected and why, or accepted and the ids and "
        "Dagster UI links of the runs it started), then for the products the runs archive, up to --wait-time.",
    )
    manual_processing_parser.add_argument(
        "--wait-time",
        type=float,
        default=None,
        help="Maximum time in seconds to wait, with --verify for the SDC's answer and the products, with --status for "
        f"anything still missing. Default is {mp.DEFAULT_VERIFY_WAIT_SECONDS} with --verify, 0 (look once) with "
        "--status.",
    )
    manual_processing_parser.add_argument(
        "--profile",
        type=str,
        help="AWS profile to sign in with: an L2 developer's team-role profile, or an SDC developer's own profile. "
        "No role is assumed. If not set, the default profile is used.",
    )

    # ===========================
    # L1A Processing
    # ===========================
    # TODO[LIBSDC-913]: remove this command; a Dagster processing request for an l1a-* processing step replaces it.
    l1a_processing_parser = subparsers.add_parser(
        "l1a-processing",
        help="Request L1A 24-hour processing for an APID and an applicable date",
        description="Request L1A day assembly by emitting an L1AProcessingRequest event to the SDC event bus. By "
        "default the L1A Preprocessor's completeness check is run. For days whose data is not and will never be "
        "complete pass --force to bypass the check instead. L0 files must already be ingested into the SDC.",
    )
    l1a_processing_parser.set_defaults(func=l1a_join.l1a_processing_cli_handler)
    l1a_processing_parser.add_argument(
        "applicable_date",
        type=str,
        help="Applicable date to process. Format: YYYY-MM-DD.",
    )
    l1a_processing_parser.add_argument(
        "--apid",
        type=int,
        required=True,
        choices=[int(apid) for apid in configured_apids()],
        help="APID to assemble into day products.",
    )
    l1a_processing_parser.add_argument(
        "--force",
        action="store_true",
        dest="force",
        help="Bypass the completeness check. Assembles all available L0 data for the applicable date.",
    )
    l1a_processing_parser.add_argument(
        "--ground-data",
        action="store_true",
        help="Assemble from ground CCSDS captures rather than flight PDS files.",
    )
    l1a_processing_parser.add_argument(
        "--reason",
        type=str,
        help="Reason for the request, carried on the event for ops and audit logging.",
    )
    l1a_processing_parser.add_argument(
        "--profile",
        type=str,
        help="AWS profile name to use for the session. If not set, the default profile is used.",
    )

    # ================================
    # ALGORITHM VERSION REGISTRATION
    # ================================
    register_algorithm_parser = subparsers.add_parser(
        "register-algorithm-image",
        help="Emit a NewAlgorithmImage event for an already-uploaded ECR image so the SDC Registrar creates "
        "its versioned Batch job definition",
    )
    register_algorithm_parser.set_defaults(func=algorithm_registration.register_algorithm_image_cli_handler)
    register_algorithm_parser.add_argument(
        "algorithm_name",
        type=str,
        choices=processing_steps,
        metavar="algorithm_name",
        help="Processing step ID (a ProcessingStepIdentifier value) whose ECR repository the image is in.",
    )
    register_algorithm_parser.add_argument(
        "algorithm_version",
        type=str,
        help="The concrete ECR image tag to register (e.g. 1.2.3). The image must already be in ECR.",
    )
    register_algorithm_parser.add_argument(
        "--image-digest",
        type=str,
        default=None,
        help="Optional image digest (sha256:...) carried for provenance; the job definition references the tag.",
    )
    register_algorithm_parser.add_argument(
        "--verify",
        action="store_true",
        help="After emitting the event, block until the Batch job definition is confirmed registered. "
        "Requires only read permissions.",
    )
    register_algorithm_parser.add_argument(
        "--timeout",
        type=float,
        default=algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS,
        help="Seconds to wait for registration verification when --verify is set. Default is "
        f"{algorithm_registration.DEFAULT_REGISTRATION_TIMEOUT_SECONDS:.0f} (5 minutes).",
    )
    register_algorithm_parser.add_argument(
        "--profile",
        type=str,
        help="AWS profile to sign in with (EventBridge, ECR, Batch): an L2 developer's team-role profile, or an SDC "
        "developer's own profile. No role is assumed. If not set, the default profile is used. The AWS region is "
        "taken from this profile's configuration.",
    )

    # ============================
    # S3 UTILITIES
    # ============================
    s3_utilities_parser = subparsers.add_parser(
        "s3-utils", help="Utilities for working with S3 archives for processing steps"
    )
    s3_utilities_parser.add_argument(
        "--profile",
        type=str,
        help="AWS profile to sign in with: an L2 developer's team-role profile, or an SDC developer's own profile. "
        "No role is assumed. If not set, the default profile is used.",
    )
    s3_utilities_subparser = s3_utilities_parser.add_subparsers(description="sub-commands for s3-utils sub-command")

    # ============================
    # S3 PUT
    # ============================
    s3_put_parser = s3_utilities_subparser.add_parser(
        "put",
        help="Stage data product files for full SDC ingest (archiving + metadata + data availability)",
    )
    s3_put_parser.set_defaults(func=s3_utilities.s3_put_cli_handler)
    s3_put_parser.add_argument(
        "file_paths",
        type=str,
        nargs="+",
        metavar="file_path",
        help="Path(s) to the file(s) to ingest. Each must be a properly named L0, ground CCSDS, Libera data product "
        "or external ancillary product file. "
        "Files are staged to the SDC Ingest Dropbox and the SDC Data Ingester handles archiving and metadata.",
    )
    s3_put_parser.add_argument(
        "--verify",
        action="store_true",
        help="After triggering ingest, block until the File Metadata base record of each file shows it ingested and "
        "archived (ingested-time and archived-time set), then report the result. Requires only read permissions.",
    )
    s3_put_parser.add_argument(
        "--timeout",
        type=float,
        default=s3_utilities.DEFAULT_VERIFY_TIMEOUT_SECONDS,
        help="Seconds to wait for ingestion verification when --verify is set. Default is "
        f"{s3_utilities.DEFAULT_VERIFY_TIMEOUT_SECONDS:.0f} (5 minutes).",
    )

    # ============================
    # S3 LIST
    # ============================
    s3_list_parser = s3_utilities_subparser.add_parser(
        "ls", help="List files in an S3 archive for a designated processing step"
    )
    s3_list_parser.set_defaults(func=s3_utilities.s3_list_cli_handler)
    s3_list_parser.add_argument(
        "product_name",
        type=str,
        choices=dpis,
        metavar="product_name",
        help="Data product ID (a DataProductIdentifier value), which determines the S3 archive bucket.",
    )

    # ============================
    # S3 COPY
    # ============================
    s3_get_object_parser = s3_utilities_subparser.add_parser("cp", help="Copy an object from one location to another.")
    s3_get_object_parser.set_defaults(func=s3_utilities.s3_copy_cli_handler)
    s3_get_object_parser.add_argument("source_path", type=str, help="The current path path to the object to retrieve")
    s3_get_object_parser.add_argument("dest_path", type=str, help="Destination path to save the object to.")
    s3_get_object_parser.add_argument("--delete", action="store_true", help="If set, deletes files copied from source")

    parsed_args = parser.parse_args(cli_args)
    return parsed_args


if __name__ == "__main__":
    main()
