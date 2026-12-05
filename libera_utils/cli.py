"""Module for the Libera SDC utilities CLI"""

import argparse

from libera_utils import kernel_maker
from libera_utils.aws import algorithm_registration, ecr_upload, l1a_join, s3_utilities
from libera_utils.aws import manual_processing as mp
from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.footprint_matching import footprint_match_algorithm
from libera_utils.l1a import l1a_algorithm
from libera_utils.l1a.l1a_packet_configs import configured_apids
from libera_utils.scene_identification import scene_id_algorithm
from libera_utils.version import version as libera_utils_version


def main(cli_args: list = None):
    """Main CLI entrypoint that runs the function inferred from the specified subcommand"""
    args = parse_cli_args(cli_args)
    args.func(args)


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
    steps_with_ecrs = [f"{name}" for name in ProcessingStepIdentifier if name.ecr_name]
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
        help=f"Algorithm name used to determine the ECR repo name, Options are:\n {steps_with_ecrs}",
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
        help="AWS profile name to use for the AWS session (ECR, EventBridge, Batch). If not set, the default "
        "profile is used. The AWS region is taken from this profile's configuration.",
    )

    # ============================
    # STEP FUNCTION MANUAL TRIGGER
    # ============================
    sfn_trigger_parser = subparsers.add_parser(
        "step-function-trigger",
        help="Manually trigger a single processing step for one applicable date",
        description="Manually trigger a single processing step for one applicable date by emitting a ManualProcessing "
        "event to the SDC event bus. The SDC runs the step end-to-end using its standard DAG (only this node, no "
        "downstream steps). Input products must already be ingested into the SDC.",
    )
    sfn_trigger_parser.set_defaults(func=mp.step_function_trigger_cli_handler)
    sfn_trigger_parser.add_argument(
        "algorithm_name",
        type=str,
        choices=processing_steps,
        help=f"ID of the algorithm (processing step) you want to run.",
    )
    sfn_trigger_parser.add_argument(
        "applicable_day", type=str, help="Day of data you want to run. Format of date: YYYY-MM-DD"
    )
    sfn_trigger_parser.add_argument(
        "--verify",
        action="store_true",
        help="After emitting the event, poll the Coordination Table to verify the job was created. The console URL "
        "for the step function is always logged regardless of this flag.",
    )
    sfn_trigger_parser.add_argument(
        "--wait-time",
        type=float,
        default=60,
        help="Maximum time in seconds to wait when verifying the job was successfully created (only used with "
        "--verify). Default is 60.",
    )
    sfn_trigger_parser.add_argument(
        "--profile",
        type=str,
        help="AWS profile name to use for the session. If not set, the default profile is used.",
    )

    # ===========================
    # MANUAL PROCESSING
    # ===========================
    manual_processing_parser = subparsers.add_parser(
        "manual-processing",
        help="Manually run a custom processing DAG (or the default DAG) for one or more applicable dates",
        description="Manually run processing by emitting a ManualProcessing event to the SDC event bus. Optionally "
        "supply a custom DAG configuration (JSON file) and/or start nodes. With no custom DAG, the SDC's default DAG "
        "is used (e.g. for reprocessing). Input products must already be ingested into the SDC.",
    )
    manual_processing_parser.set_defaults(func=mp.manual_processing_cli_handler)
    manual_processing_parser.add_argument(
        "applicable_dates",
        type=str,
        nargs="+",
        metavar="applicable_date",
        help="One or more applicable dates to process. A separate job is created per date. Format: YYYY-MM-DD",
    )
    manual_processing_parser.add_argument(
        "--dag-config",
        type=str,
        help="Path to a JSON file containing a custom DAG configuration (ProcessingSystemDagConfig). If omitted, the "
        "SDC's default DAG is used.",
    )
    manual_processing_parser.add_argument(
        "--start-steps",
        type=str,
        nargs="*",
        choices=processing_steps,
        help="Processing step IDs to start from (entry nodes). If omitted, the DAG's root nodes are used.",
    )
    manual_processing_parser.add_argument(
        "--no-process-downstream",
        action="store_false",
        dest="process_downstream",
        help="Run only the start nodes, without their downstream descendants.",
    )
    manual_processing_parser.add_argument(
        "--verify",
        action="store_true",
        help="After emitting the event, poll the Coordination Table to verify the job(s) were created. The console "
        "URL(s) for the step function(s) are always logged regardless of this flag.",
    )
    manual_processing_parser.add_argument(
        "--wait-time",
        type=float,
        default=60,
        help="Maximum time in seconds to wait when verifying the job(s) were created (only used with --verify). "
        "Default is 60.",
    )
    manual_processing_parser.add_argument(
        "--profile",
        type=str,
        help="AWS profile name to use for the session. If not set, the default profile is used.",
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
        help=f"Algorithm name used to determine the ECR repo name. Options are:\n {steps_with_ecrs}",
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
        help="AWS profile name to use for the AWS session (EventBridge, ECR, Batch). If not set, the default "
        "profile is used. The AWS region is taken from this profile's configuration.",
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
        help="AWS profile name to use when accessing S3. If not set, the default profile is used.",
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
        help=f"The data product name string. Used to determine the S3 archive bucket name. Options are: {dpis}",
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
