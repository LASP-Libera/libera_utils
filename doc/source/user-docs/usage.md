# Basic Usage

## Command Line Interface

The CLI is installed as an executable in your virtual environment during installation of `libera_utils`.

### Top Level Command `libera-utils`

This is the top level command that contains all the nested sub-commands.

```shell
usage: libera-utils [-h] [--version]
                    {make-kernel,ecr-upload,step-function-trigger,manual-processing,l1a-processing,register-algorithm-image,s3-utils} ...

Libera SDC utilities CLI

options:
  -h, --help            show this help message and exit
  --version             print current version of the CLI

subcommands:
  sub-commands for libera-utils CLI

  {make-kernel,ecr-upload,step-function-trigger,manual-processing,l1a-processing,register-algorithm-image,s3-utils}
    make-kernel         generate SPICE kernels from a manifest file
    ecr-upload          Upload a docker image to the ECR repository for a specific algorithm and register its
                        version(s)
    step-function-trigger
                        Request one processing step for one applicable date
    manual-processing   Request processing of one or more steps (and optionally their downstream steps) for one
                        or more applicable dates
    l1a-processing      Request L1A 24-hour processing for an APID and an applicable date
    register-algorithm-image
                        Emit a NewAlgorithmImage event for an already-uploaded ECR image so the SDC Registrar
                        creates its versioned Batch job definition
    s3-utils            Utilities for working with S3 archives for processing steps

```

### Signing in

Every command that calls AWS runs with the sign-in it is given, `--profile` or the default AWS credentials (e.g.
`AWS_PROFILE`), and assumes no role. AWS decides what that sign-in may do.

- An L2 developer signs in with their team-role profile: a profile that signs in to the L2 developer SSO role
  (`source_profile`) and from it to their team's role (`role_arn`). The same profile works for the CLI, a Science
  Analysis Environment and, through Switch Role, the AWS console. botocore renews the team role's credentials as they
  expire, so a long `--verify` wait keeps working until the SSO sign-in itself expires.
- An SDC developer signs in with their own SSO profile.

An example team-role profile in `~/.aws/config`, for the L2-Unfiltering team:

```ini
[sso-session libera]
sso_start_url = https://d-9067c5bbc5.awsapps.com/start#
sso_region = us-east-1
sso_registration_scopes = sso:account:access

[profile l2-base]
sso_session = libera
sso_account_id = <account id>
sso_role_name = <the L2 developer SSO role>
region = us-west-2

[profile l2-unfiltering]
source_profile = l2-base
role_arn = arn:aws:iam::<account id>:role/L2Developer/L2-Unfiltering
role_session_name = <your email>
region = us-west-2
```

Set `role_session_name` to your email. A manual processing request records it as the requester; without it, the
requester is botocore's default session name, `botocore-session-<number>`.

When AWS refuses a call, the command ends with one message naming the role you are signed in as and what to do next,
and exits with a non-zero status. When the team role itself cannot be assumed, the message names the profile: check
that its `role_arn` names your team's role, and if it does, ask the SDC team to add you to that team's allow list.

### Sub-Command `ecr-upload`

This is a tool to upload a docker image to AWS ECR. The image name and tag identify the local docker image while
the `--ecr-tags` option specifies the tags to apply to the image in ECR. If `--ecr-tags` is not provided, only the
`latest` tag is applied by default. If `--ecr-tags` is specified, include `latest` explicitly if it should also be
applied.

By default the console shows a concise summary of each push (start, a per-tag summary of layers pushed, and the
resulting image digest). Pass `-v`/`--verbose` for DEBUG-level output including per-layer Docker push detail.

#### Pushing a version tag that already exists

Before pushing, `ecr-upload` checks the repository for every requested tag other than `latest`. If any of them
already exists, whatever image it holds, `ecr-upload` fails with `ImageTagAlreadyExistsError` naming each such tag and
the repository, and pushes and registers nothing. `latest` is never checked and can always be pushed again. The check
needs `ecr:DescribeImages` on the repository, the same call `--verify` makes. If another push takes a requested tag
between the check and the push, ECR refuses it and `ecr-upload` fails with the same error, without retrying; version
tags pushed before it stay pushed, and `latest`, pushed last, does not move.

An existing version tag can be pushed again only after the image it tags is deleted from the repository by hand, for
example in the AWS console; the error message links the repository's console page.
Otherwise, push the image under a new version tag. If the image already under the tag is the one you meant and its
version was never registered, register it with
{ref}`register-algorithm-image <sub-command-register-algorithm-image>` instead of pushing again.

#### Registering the uploaded image

Uploading an image to the ECR does not, by itself, make a specific algorithm version runnable in the SDC: the
processing step function resolves a requested version by looking for an AWS Batch **job definition** that references
the matching image. For this reason `ecr-upload` **always** registers the version(s) it uploads: after pushing, it
emits a `NewAlgorithmImage` event for each non-`latest` ECR tag pushed, so the SDC Registrar creates the
corresponding versioned Batch job definition automatically.

```{tip}
Because `ecr-upload` registers for you, you do **not** need to run the standalone
{ref}`register-algorithm-image <sub-command-register-algorithm-image>` command after an upload. Use the standalone
command only when the image was already uploaded previously (see that section for details).
```

Because `latest` is a moving pointer rather than a concrete version, it is never registered; if the only tag pushed
is `latest`, the command logs a warning and registers nothing. Add `--verify` to block until each registered Batch
job definition is confirmed created **and** its ECR image is confirmed present, waiting up to `--timeout` seconds
(default 300). Verification needs only read permissions.

```text
usage: libera-utils ecr-upload [-h] [--image-tag IMAGE_TAG] [--ecr-tags ECR_TAGS [ECR_TAGS ...]]
                               [--ignore-docker-config] [-v] [--verify] [--timeout TIMEOUT]
                               [--profile PROFILE]
                               algorithm_name image_name

positional arguments:
  algorithm_name        Processing step ID (a ProcessingStepIdentifier value) whose ECR repository the image is in.
  image_name            Local image to upload, as `image-name:image-tag` (e.g. `my-image:1.2.3`). The
                        tag is required; latest is not assumed, so pass it explicitly if that is the
                        image you mean.

options:
  -h, --help            show this help message and exit
  --image-tag IMAGE_TAG
                        (DEPRECATED) The current tag of the local image that will be uploaded. Give the tag
                        as part of the image name instead (e.g. `my-image:1.2.3`). If both are given, they
                        must agree.
  --ecr-tags ECR_TAGS [ECR_TAGS ...]
                        Tags to apply in ECR. Default is latest.
  --ignore-docker-config
                        Ignore the standard docker config.json to bypass the credential store
  -v, --verbose         Enable DEBUG-level console logging, including per-layer Docker push detail. Without this,
                        console logging is at INFO (push start, a per-tag summary, and the resulting digest).
  --verify              After registering, block until each Batch job definition is confirmed created and its ECR
                        image is confirmed present. Requires only read permissions.
  --timeout TIMEOUT     Seconds to wait for registration verification when --verify is set. Default is 300 (5 minutes).
  --profile PROFILE     AWS profile to sign in with (ECR, EventBridge, Batch): an L2 developer's team-role
                        profile, or an SDC developer's own profile. No role is assumed. If not set, the default
                        profile is used. The AWS region is taken from this profile's configuration.
```

Current L2 processing step identifiers include:

```text
l2-unf-rad-cam
l2-cf-cam
l2-cf-cam-camtime
l2-nb-bb-cam-camtime
l2-toa-flux-cam
l2-unf-rad-imager
l2-comp-flux
l2-nb-bb-imager-camtime
l2-toa-flux-imager
```

The local image is named the same way `docker` names it: give the tag directly in the positional image
argument, as `image-name:image-tag`. The tag is **required**: algorithm images are built under an explicit
`docker build -t <name>:<version>`, so a local `latest` usually does not exist, and omitting the tag now fails
immediately with an explanatory error rather than dying later on a missing `image-name:latest`. If `latest` is
genuinely the image you want, pass `my-image:latest` explicitly. The `--image-tag` option is a deprecated way
of supplying the same tag separately; it still works, but if both are given they must agree or the command
errors out.

Example usage:

```shell
# Upload the locally built sfc-flux:1.2.3 image (registration of 1.2.3 happens automatically):
libera-utils ecr-upload l2-comp-flux recently-built-sfc-flux:1.2.3 --ecr-tags latest 1.2.3 --ignore-docker-config

# Upload, register, and verify the Batch job definition and ECR image in one step:
libera-utils ecr-upload l2-comp-flux recently-built-sfc-flux:1.2.3 --ecr-tags latest 1.2.3 --verify

# Deprecated equivalent of the first example, kept working for backwards compatibility:
libera-utils ecr-upload l2-comp-flux recently-built-sfc-flux --image-tag 1.2.3 --ecr-tags latest 1.2.3

# Errors out: no local tag given, and latest is not assumed.
libera-utils ecr-upload l2-comp-flux recently-built-sfc-flux --ecr-tags latest 1.2.3
```

To get a list of specific algorithm names allowed in this command, run `libera-utils ecr-upload -h`

(sub-command-register-algorithm-image)=

### Sub-Command `register-algorithm-image`

Emits a `NewAlgorithmImage` event for an ECR image that has **already been uploaded**, so the SDC Registrar creates
the corresponding versioned Batch job definition. This is the standalone equivalent of the registration that
`ecr-upload` performs automatically.

```{important}
If you are uploading the image now, just use `ecr-upload`, which registers the version(s) for you — there is no need
to run `register-algorithm-image` separately in that case. Use `register-algorithm-image` only when the image is
already in the ECR (for example, you need to (re)register a version without re-pushing the image).
```

Provide the `algorithm_name` and the concrete `algorithm_version` (the ECR image tag to register). Add `--verify`
to block until the Batch job definition is confirmed registered **and** the referenced ECR image is confirmed
present (up to `--timeout` seconds, default 300; read-only). The image-presence check runs even if a matching job
definition already exists, so you never register a job definition for an image that is not actually in the ECR.
`--image-digest` is optional and carried only for provenance — the job definition references the tag, not the
digest.

```text
usage: libera-utils register-algorithm-image [-h] [--image-digest IMAGE_DIGEST] [--verify] [--timeout TIMEOUT]
                                             [--profile PROFILE]
                                             algorithm_name algorithm_version

positional arguments:
  algorithm_name        Processing step ID (a ProcessingStepIdentifier value) whose ECR repository the image is in.
  algorithm_version     The concrete ECR image tag to register (e.g. 1.2.3). The image must already be in ECR.

options:
  -h, --help            show this help message and exit
  --image-digest IMAGE_DIGEST
                        Optional image digest (sha256:...) carried for provenance; the job definition references
                        the tag.
  --verify              After emitting the event, block until the Batch job definition is confirmed registered.
                        Requires only read permissions.
  --timeout TIMEOUT     Seconds to wait for registration verification when --verify is set. Default is 300 (5 minutes).
  --profile PROFILE     AWS profile to sign in with (ECR, EventBridge, Batch): an L2 developer's team-role
                        profile, or an SDC developer's own profile. No role is assumed. If not set, the default
                        profile is used. The AWS region is taken from this profile's configuration.
```

Example usage:

```shell
# Register (and verify) a version whose image is already in the ECR:
libera-utils register-algorithm-image l2-comp-flux 1.2.3 --verify
```

### Sub-Command `make-kernel jpss-spk`

```shell
usage: libera-utils make-kernel jpss-spk [-h] --outdir OUTDIR [--overwrite] [-v] packet_data_filepaths [packet_data_filepaths ...]

positional arguments:
  packet_data_filepaths
                        paths to L0 packet files

options:
  -h, --help            show this help message and exit
  --outdir OUTDIR, -o OUTDIR
                        output directory for generated SPK
  --overwrite           force overwriting an existing kernel if it exists
  -v, --verbose         set DEBUG level logging output
```

### Sub-Command `make-kernel jpss-ck`

```shell
usage: libera-utils make-kernel jpss-ck [-h] --outdir OUTDIR [--overwrite] [-v] packet_data_filepaths [packet_data_filepaths ...]

positional arguments:
  packet_data_filepaths
                        paths to L0 packet files

options:
  -h, --help            show this help message and exit
  --outdir OUTDIR, -o OUTDIR
                        output directory for generated CK
  --overwrite           force overwriting an existing kernel if it exists
  -v, --verbose         set DEBUG level logging output
```

### Sub-Command `make-kernel azel-ck`

```shell
usage: libera-utils make-kernel azel-ck [-h] [--azimuth] [--elevation] --outdir OUTDIR [--overwrite] [--csv] [-v] packet_data_filepaths [packet_data_filepaths ...]

positional arguments:
  packet_data_filepaths
                        paths to L0 packet files

options:
  -h, --help            show this help message and exit
  --azimuth             generate ck for Azimuth
  --elevation           generate ck for Elevation
  --outdir OUTDIR, -o OUTDIR
                        output directory for generated CK
  --overwrite           force overwriting an existing kernel if it exists
  --csv                 the provided Az and El packet_data_filepaths are ASCII csv files instead of binary CCSDS
  -v, --verbose         set DEBUG level logging output (otherwise set by LIBSDP_STREAM_LOG_LEVEL)
```

### Sub-Command `manual-processing`

Sends one manual processing request to the SDC event bus. The SDC runs the start steps (and, with
`--process-downstream`, every step downstream of them) from its processing DAG, one run per date; these runs wait
behind routine processing. Input products must already be ingested.

The request is sent with your sign-in (see [Signing in](#signing-in)), as the role you signed in with: its source is
`processing-request.` followed by the role's name exactly as AWS gives it, such as `processing-request.L2-Unfiltering`
from the L2-Unfiltering team role. The CLI does not decide who may request what. AWS decides whether your sign-in may
send the request, and an L2 team role may send only as itself. A request from an L2 team role may run only that
team's steps; a request from any other sign-in may run any step.

Before sending, the CLI shows the whole request (the source it is sent as, requester, request id, campaign, dates,
start steps, whether downstream steps run, and the run config) and sends it only when you answer `y` or `yes`. `-y`
sends without asking; a script or CI job must pass it, since with no input to read an answer from the command fails.

The CLI prints the request id. Keep it: use it to look up the status of the request and its runs later, with
`manual-processing --status <request id>`. `--verify` waits for the SDC's answer (accepted with its run ids, or
rejected and why), then for the products its runs archive, and reports what is archived and what is not yet, all
within `--wait-time`. It logs the Dagster UI link of each run and of all the request's runs, which open from the LASP
network or VPN. A run that fails and that Dagster will not retry stops the wait for its products, and the command ends
in an error naming each such run and its reason; a run Dagster retries is still waited for.
Runs can take hours, so pass a long `--wait-time`, or look the request up later. The SDC checks the request against
its processing DAG (from a team role, the team owns every step in the run; each pinned step is in the run; each pinned
product is an input of its step), so a request can be rejected after it is sent.

```text
usage: libera-utils manual-processing [-h]
                                      (--applicable-dates DATE [DATE ...] | --start-date START_DATE |
                                       --status REQUEST_ID)
                                      [--end-date END_DATE] [--start-steps STEP [STEP ...]]
                                      [--process-downstream] [--run-config RUN_CONFIG]
                                      [--campaign CAMPAIGN] [-y] [--verify] [--wait-time WAIT_TIME]
                                      [--profile PROFILE]

options:
  -h, --help            show this help message and exit
  --applicable-dates DATE [DATE ...]
                        One or more applicable dates to process, one run per date. Format: YYYY-MM-DD
  --start-date START_DATE
                        First applicable date of a range to process, with --end-date.
  --status REQUEST_ID   Look up a request sent earlier instead of sending one. Takes only --wait-time and --profile.
  --end-date END_DATE   Last applicable date (included) of a range to process, with --start-date.
  --start-steps STEP [STEP ...]
                        Processing step IDs (ProcessingStepIdentifier values) to run; required to send a request.
  --process-downstream  Also run every step downstream of the start steps.
  --run-config RUN_CONFIG
                        Version pins, as a JSON object or the path to a JSON file holding one.
  --campaign CAMPAIGN   Label put on every run the request starts (one per date), tying a multi-day request's runs
                        together. Default: manual-requests-<current UTC time>.
  -y, --yes             Send the request without showing it and asking first. A script or CI job must pass it.
  --verify              Wait for the SDC's answer and log the runs' Dagster UI links, then wait for the products the
                        runs archive.
  --wait-time WAIT_TIME
                        Maximum time in seconds to wait. Default is 120 with --verify, 0 (look once) with --status.
  --profile PROFILE     AWS profile to sign in with: an L2 developer's team-role profile, or an SDC developer's own
                        profile. No role is assumed. If not set, the default profile is used.
```

`--run-config` pins versions for some steps of the run, one entry per step. `algorithm_version` replaces the
step's algorithm image version spec, and `input_version_specs` the version specs of some of its own inputs, keyed by
product id. A spec is a PEP 440 specifier (`"==1.2.0"`, `">=1.0,<2.0"`) or a list of exact versions. Steps left out
use the versions the processing DAG gives them. An L1A step may also set `"force": true` (a JSON boolean), to write
its product from the L0 present, skipping its day coverage check; on any other step it is an error.

`--campaign` sets the campaign id, a label the SDC puts on every run the request starts, one per date. It is what ties
the runs of a multi-day request, such as a reprocessing campaign, together, so give one that names the work
(`l1b-cam-november`). Without it the runs get `manual-requests-<UTC time the request was built>`, which still marks
them as manually requested.

```shell
# One step, one date:
libera-utils manual-processing --applicable-dates 2026-11-23 --start-steps l1b-cam --campaign l1b-cam-november
# A step and everything downstream of it over a date range, pinning an L2 step's algorithm version:
libera-utils manual-processing --start-date 2026-11-22 --end-date 2026-11-23 --start-steps l1b-cam \
    --process-downstream --run-config '{"l2-unf-rad-cam": {"algorithm_version": "==1.2.0"}}' --verify
# Pins from a file, here pinning the version of an input:
#   pins.json: {"l2-toa-flux-cam": {"input_version_specs": {"UNF-RAD-CAM": "==1.2.0"}}}
libera-utils manual-processing --applicable-dates 2026-11-22 --start-steps l2-toa-flux-cam --run-config pins.json
```

`--status <request id>` looks up a request sent earlier with `manual-processing` or `step-function-trigger`, by the
request id the command printed (`step-function-trigger --status` makes the same lookup): whether the SDC accepted it
(and its runs, with their Dagster UI links) or rejected it (and why), any run that failed, and the products its runs
have archived so far. It looks once, or waits up to `--wait-time` for what is still missing. It reads with your
sign-in.

```shell
# Look once:
libera-utils manual-processing --status 01KB8Z5W7Q2R3S4T5V6W7X8Y9Z
# Wait up to an hour for the products still missing:
libera-utils manual-processing --status 01KB8Z5W7Q2R3S4T5V6W7X8Y9Z --wait-time 3600
```

### Sub-Command `step-function-trigger`

`step-function-trigger` is `manual-processing` restricted to one step, one date, never its downstream steps, and no
`--run-config` or `--campaign`. It runs the same code (`step_function_trigger` calls `start_manual_processing`), sends
the same request and shows it for confirmation the same way, as the role you signed in with. A request from an L2 team
role may run only that team's steps; a request from any other sign-in may run any step. With `--status <request id>`,
it looks up a request sent earlier instead, the same lookup as `manual-processing --status`.

```text
usage: libera-utils step-function-trigger [-h] [--status REQUEST_ID] [-y] [--verify] [--wait-time WAIT_TIME]
                                          [--profile PROFILE]
                                          [algorithm_name] [applicable_day]

positional arguments:
  algorithm_name        Processing step ID (a ProcessingStepIdentifier value); from an L2 team role, a step your
                        team owns. Required to send a request.
  applicable_day        Day of data you want to run; required to send a request. Format: YYYY-MM-DD

options:
  -h, --help            show this help message and exit
  --status REQUEST_ID   Look up a request sent earlier instead of sending one. Takes only --wait-time and --profile.
  -y, --yes             Send the request without showing it and asking first. A script or CI job must pass it.
  --verify              Wait for the SDC's answer and log the run's Dagster UI link, then wait for the products
                        the run archives.
  --wait-time WAIT_TIME
                        Maximum time in seconds to wait. Default is 120 with --verify, 0 (look once) with --status.
  --profile PROFILE     AWS profile to sign in with: an L2 developer's team-role profile, or an SDC developer's own
                        profile. No role is assumed. If not set, the default profile is used.
```

```shell
libera-utils step-function-trigger l2-cf-cam 2026-11-22 --verify
libera-utils step-function-trigger --status 01KB8Z5W7Q2R3S4T5V6W7X8Y9Z
```

### Sub-Command `l1a-processing`

Emits one `L1AProcessingRequest` event to the SDC event bus. The L1A Preprocessor then runs day
assembly for the given APID and applicable date. By default day assembly runs the completeness
check, which retries a day without waiting for new L0; `--force` skips the check, for a day whose
L0 will never be complete. The L0 files must already be ingested.

```shell
usage: libera-utils l1a-processing [-h]
                                   --apid {11,1000,1002,1035,1036,1040,1043,1044,1048,1051,1057,1060}
                                   [--force] [--ground-data] [--reason REASON] [--profile PROFILE]
                                   applicable_date

positional arguments:
  applicable_date       Applicable date to process. Format: YYYY-MM-DD.

options:
  -h, --help            show this help message and exit
  --apid {11,1000,1002,1035,1036,1040,1043,1044,1048,1051,1057,1060}
                        APID to assemble into day products.
  --force               Bypass the completeness check. Assembles all available L0 data for the
                        applicable date.
  --ground-data         Assemble from ground CCSDS captures rather than flight PDS files.
  --reason REASON       Reason for the request, carried on the event for ops and audit logging.
  --profile PROFILE     AWS profile name to use for the session. If not set, the default profile
                        is used.
```

```shell
# Assemble a partial day of RAD samples regardless of coverage:
libera-utils l1a-processing --apid 1036 2026-07-12 --force --reason "campaign ended mid-day"
# Re-run the completeness check for a day of ground NOM-HK captures:
libera-utils l1a-processing --apid 1057 2026-07-06 --ground-data
```

### Sub-Command `s3-utils`

Utilities for working with the SDC's S3 archives. The `--profile` option (or default boto authentication, e.g.
`AWS_PROFILE`) selects the AWS credentials used for all sub-commands. It must be supplied _before_ the sub-command,
e.g. `libera-utils s3-utils --profile my-profile put ...`.

```shell
usage: libera-utils s3-utils [-h] [--profile PROFILE] {put,ls,cp} ...

options:
  -h, --help         show this help message and exit
  --profile PROFILE  AWS profile to sign in with: an L2 developer's team-role profile, or an SDC developer's own
                     profile. No role is assumed. If not set, the default profile is used.
```

#### Sub-Command `s3-utils put`

Stages one or more Libera data product files for ingest into the SDC. This does **not** write directly to an archive
bucket. Instead, each file is uploaded to the SDC Ingest Dropbox bucket and `NewFilesAvailable` events are emitted to
the SDC event bus. The SDC Data Ingester service then archives the files and creates the associated file metadata and
data availability records — exactly as it does for files produced by automated processing steps. The command returns
once the files are staged and the events are emitted; the ingest itself runs asynchronously, so it may take a few
minutes for files to appear in their archive bucket.

Each event describes at most `MAX_FILES_PER_INGEST_EVENT` (5) files, so that one Data Ingester invocation can archive
them within its 10 minute limit. The exception is a construction record (`file_number` 0) and the PDS files that share
its SCID, first APID, created time and numeric ID, which share one event whatever their count: the ingester archives a
CR ahead of the PDS files that read it only within a single event. PDS files whose construction record is not in the
batch are split at the same limit.

Each path must be a properly named L0, ground CCSDS, daily or version-partitioned Libera data product, or external
ancillary product file (manifests and other filename types are rejected).

By default the command returns as soon as the files are staged and the events are emitted. Pass `--verify` to instead
block until each staged file is confirmed ingested: its File Metadata base record (sort key `#`) exists and has both
`ingested-time`, set when the Data Ingester ingests the file, and `archived-time`, set once it has moved the file to
its archive bucket. Every staged file is verified, whatever its product. Verification needs only read permissions. Use
`--timeout` to control how long to wait (default 300 seconds); if any file is not fully ingested by then the command
logs a per-file summary and exits with an error.

```shell
usage: libera-utils s3-utils put [-h] [--verify] [--timeout TIMEOUT] file_path [file_path ...]

positional arguments:
  file_path          Path(s) to the file(s) to ingest. Each must be a properly named L0, ground CCSDS, Libera data
                     product or external ancillary product file. Files are staged to the SDC Ingest Dropbox and the
                     SDC Data Ingester handles archiving and metadata.

options:
  -h, --help         show this help message and exit
  --verify           After triggering ingest, block until the File Metadata base record of each file shows it ingested
                     and archived (ingested-time and archived-time set), then report the result. Requires only read
                     permissions.
  --timeout TIMEOUT  Seconds to wait for ingestion verification when --verify is set. Default is 300 (5 minutes).
```

Example usage:

```shell
libera-utils s3-utils --profile my-profile put \
  LIBERA_L1B_RAD-4CH_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc \
  LIBERA_L2_CF-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc

# Stage one file and block until it is confirmed fully ingested (or 10 minutes elapse):
libera-utils s3-utils --profile my-profile put --verify --timeout 600 \
  LIBERA_L1B_RAD-4CH_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc
```

#### Sub-Command `s3-utils ls`

Lists the files currently in the archive bucket for a given data product.

```shell
usage: libera-utils s3-utils ls [-h] product_name

positional arguments:
  product_name  Data product ID (a DataProductIdentifier value), which determines the S3 archive bucket.

options:
  -h, --help    show this help message and exit
```

#### Sub-Command `s3-utils cp`

Copies an object between local and S3 locations (in either direction).

```shell
usage: libera-utils s3-utils cp [-h] [--delete] source_path dest_path

positional arguments:
  source_path  The current path to the object to retrieve
  dest_path    Destination path to save the object to

options:
  -h, --help   show this help message and exit
  --delete     If set, deletes files copied from source
```
