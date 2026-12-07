"""FMATCH algorithm runner for the Libera radiometer and WFOV camera.

One runner, :func:`run_algorithm`, writes all four FMATCH products (CAM, CAM-CAMTIME, IMAGER, IMAGER-CAMTIME) from an
input manifest. The product is chosen by the manifest's ``configuration["processing_step_id"]``, or the
``--processing_step_id`` option of ``libera-utils fmatch``, which names one of the ``ProcessingStepIdentifier``
members keyed in ``RUNNER_CONFIGS``. Every input, the ancillary granules included, is picked out of the manifest's
``files`` by the product its filename parses to.

See the FMATCH user guide (``doc/source/user-docs/fmatch.md``) for the manifest contract, the environment, ancillary
staging and how to add a variant.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from cloudpathlib import AnyPath, S3Path

# Importing the readers subpackage is what populates ReaderRegistry: every concrete
# reader self-registers at class-definition time via AncillaryReader.__init_subclass__,
# which only happens once its module has been imported. Without this import the
# registry would be empty and every mode would resolve to zero readers.
import libera_utils.footprint_matching.readers  # noqa: F401  (imported for its registration side effect)
from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.footprint_matching.product import (
    L1B_CONE_ANGLE_RATE_VARIABLE,
    L1B_PASSTHROUGH_VARIABLES,
    L1B_SCAN_REFERENCE_VARIABLES,
    FmatchInputError,
    camtime_real_cell_mask,
    fmatch_time_variable,
    is_camera_timescale_mode,
    pseudofootprints_from_camtime_dataset,
    write_fmatch_product,
)
from libera_utils.footprint_matching.readers.registry import ReaderRegistry
from libera_utils.footprint_matching.types import OperationalMode
from libera_utils.io.filenaming import (
    ANCILLARY_ARCHIVE_MEMBER_CLASSES,
    AbstractDataProductFilename,
    AbstractValidFilename,
    AncillaryVersionArchiveFilename,
    DailyAncillaryDataProductFilename,
    LiberaDataProductFilename,
)
from libera_utils.io.manifest import Manifest, resolve_processing_step_id
from libera_utils.io.smart_open import is_s3, smart_copy_file, smart_open
from libera_utils.logutil import configure_task_logging
from libera_utils.version import version

if TYPE_CHECKING:
    from collections.abc import Sequence

    from libera_utils.footprint_matching.types import PseudoFootprint

logger = logging.getLogger(__name__)


# Name of the time coordinate variable inside the L1B radiometer file. xarray decodes
# its CF "nanoseconds since 1958-01-01" units into datetime64[ns], which is exactly
# the dtype the FMATCH RADIOMETER_TIME coordinate declares.
L1B_TIME_VARIABLE: str = "radiometer_time"

# Name of the FMATCH product's radiometer time coordinate (the key the L1B reader
# returns the decoded L1B times under).
FMATCH_RADIOMETER_TIME_COORDINATE: str = "RADIOMETER_TIME"

# Key under which load_l1b_radiometer_inputs returns every radiometer time of the L1B granule, footprints it drops
# included. It is not a product variable and is not aligned with the footprints; the CF-CAM match reads it.
L1B_GRANULE_TIME_KEY: str = "granule_radiometer_time"

# Name of the per-footprint cloud fraction in CF-CAM (one value per radiometer footprint) and CF-CAM-CAMTIME (one
# value per pseudo-footprint), as the Camera Cloud Fraction algorithm writes it.
CF_CAM_CLOUD_FRACTION_VARIABLE: str = "cam_cloud_fraction"

# The ``units`` the CF-CAM and CF-CAM-CAMTIME cloud fraction must state: a fraction, as the Camera Cloud Fraction
# algorithm writes it. FMATCH-CAM and FMATCH-CAM-CAMTIME convert it to the percent Cloud_Fraction_Camera is written in.
CF_CAM_CLOUD_FRACTION_UNITS: str = "1"

# CF-CAM carries the L1B RAD-4CH time coordinate under its L1B name, and its rows are matched to the L1B footprints
# by exact equality on it.
CF_CAM_TIME_VARIABLE: str = L1B_TIME_VARIABLE


class CloudFractionTimeMismatchError(ValueError):
    """The CF-CAM rows do not line up with the L1B RAD-4CH footprints they are matched to.

    Raised when two CF-CAM rows share a radiometer time, when a CF-CAM cloud fraction falls inside an L1B granule's
    time span without matching one of its footprints, or when no footprint of the granule matches any CF-CAM row.
    """


@dataclass(frozen=True)
class RadiometerCloudFraction:
    """The CF-CAM cloud fraction of every CF-CAM input of one run, keyed by radiometer time.

    Read once per run by :func:`load_cf_cam_cloud_fraction` and matched to each L1B input's footprints by
    :meth:`values_for`.

    Attributes
    ----------
    radiometer_time : numpy.ndarray
        Sorted, unique ``datetime64[ns]`` radiometer times (UTC, decoded from nanoseconds since the CCSDS epoch,
        1958-01-01) of the CF-CAM rows.
    cloud_fraction : numpy.ndarray
        ``float32`` cloud fraction in percent, aligned with ``radiometer_time``; ``NaN`` where CF-CAM wrote fill.
    file_names : tuple[str, ...]
        Names of the CF-CAM files the values were read from, recorded in each product's provenance.
    """

    radiometer_time: np.ndarray
    cloud_fraction: np.ndarray
    file_names: tuple[str, ...]

    def _match(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return, for each of ``times``, the index of the CF-CAM row at that exact time, and whether one exists."""
        n_rows = self.radiometer_time.size
        index = np.minimum(np.searchsorted(self.radiometer_time, times), max(n_rows - 1, 0))
        matched = (self.radiometer_time[index] == times) if n_rows else np.zeros(times.shape, bool)
        return index, matched

    def values_for(self, footprint_time: np.ndarray, *, granule_time: np.ndarray) -> np.ndarray:
        """Return the cloud fraction of each L1B footprint, matched by exact radiometer time.

        CF-CAM covers only the footprints the camera sees, so a footprint with no CF-CAM row takes ``NaN``. A CF-CAM
        row outside the granule's time span belongs to another granule and is ignored, and so is a row at the time
        of a footprint the L1B read drops (see :func:`load_l1b_radiometer_inputs`), which has no row in the product.

        Parameters
        ----------
        footprint_time : numpy.ndarray
            ``datetime64[ns]`` radiometer times of one L1B input's usable footprints.
        granule_time : numpy.ndarray
            ``datetime64[ns]`` radiometer times of every record of the same L1B input, the dropped ones included.

        Returns
        -------
        numpy.ndarray
            ``float32`` cloud fraction in percent, one per footprint; ``NaN`` where CF-CAM has no value.

        Raises
        ------
        CloudFractionTimeMismatchError
            If a CF-CAM row with a cloud fraction lies inside the span of ``granule_time`` but matches none of its
            times, which means the two products disagree on the radiometer times; or if no record of the granule
            matches a CF-CAM row, which means the CF-CAM inputs do not cover this granule.
        """
        footprint_time = np.asarray(footprint_time, dtype="datetime64[ns]")
        granule_time = np.asarray(granule_time, dtype="datetime64[ns]")
        granule_index, granule_matched = self._match(granule_time)

        in_span = (self.radiometer_time >= granule_time.min()) & (self.radiometer_time <= granule_time.max())
        unmatched_rows = in_span & np.isfinite(self.cloud_fraction)
        unmatched_rows[granule_index[granule_matched]] = False
        if unmatched_rows.any():
            raise CloudFractionTimeMismatchError(
                f"{int(unmatched_rows.sum())} CF-CAM cloud fraction value(s) fall inside the L1B granule "
                f"{granule_time.min()} to {granule_time.max()} but match no L1B time (first "
                f"{self.radiometer_time[unmatched_rows][0]}). CF-CAM must carry the L1B RAD-4CH {CF_CAM_TIME_VARIABLE} "
                f"values unchanged; regenerate CF-CAM ({', '.join(self.file_names)}) from this L1B RAD-4CH granule."
            )
        if not granule_matched.any():
            raise CloudFractionTimeMismatchError(
                f"No CF-CAM row matches a record of the L1B granule {granule_time.min()} to "
                f"{granule_time.max()}; the CF-CAM inputs ({', '.join(self.file_names)}) do not cover it. Stage the "
                "CF-CAM product generated from this L1B RAD-4CH granule in the input manifest."
            )

        index, matched = self._match(footprint_time)
        values = np.full(footprint_time.shape, np.nan, dtype=np.float32)
        values[matched] = self.cloud_fraction[index[matched]]
        logger.info("Matched CF-CAM cloud fraction to %d of %d footprints", int(matched.sum()), matched.size)
        return values


@dataclass(frozen=True)
class FmatchRunnerConfig:
    """Everything that distinguishes one FMATCH runner from another.

    Attributes
    ----------
    mode : OperationalMode
        The FMATCH operational mode this runner produces. Drives the product
        definition, the time coordinate, the active reader set, and which assembly
        path (camera- or radiometer-timescale) is taken.
    input_product_id : DataProductIdentifier
        The product that counts as this runner's Libera input: ``l1b_rad`` (``RAD-4CH``) for
        radiometer-timescale modes, and the CF-CAM-CAMTIME product (``l2_cf_cam_camtime``) for
        camera-timescale modes, which read their pseudo-footprints (and, for CAM-CAMTIME, the
        cloud fraction) from that product. Manifest files with any other product id (or
        unparsable names) are skipped.
    cloud_fraction_product_id : DataProductIdentifier or None
        The separate Camera Cloud Fraction product a radiometer-timescale run requires and merges as
        ``cloud_fraction_camera`` (CF-CAM, ``l2_cf_cam``). ``None`` for the camera-timescale modes
        (FMATCH-CAM-CAMTIME's cloud fraction is bundled in ``input_product_id``) and the IMAGER modes.
    log_prefix : str
        Short label used in task-log filenames (e.g. ``fmatch_cam``).
    reads_camtime_cloud_fraction : bool
        Whether the run reads ``cam_cloud_fraction`` from its CF-CAM-CAMTIME input along with the pseudo-footprints,
        converts it to percent and writes it as ``cloud_fraction_camera``. True for FMATCH-CAM-CAMTIME only.
    """

    mode: OperationalMode
    input_product_id: DataProductIdentifier
    cloud_fraction_product_id: DataProductIdentifier | None
    log_prefix: str
    reads_camtime_cloud_fraction: bool = False

    @property
    def is_camera_timescale(self) -> bool:
        """True when this runner's mode is indexed on ``CAMERA_TIME`` rather than ``RADIOMETER_TIME``."""
        return is_camera_timescale_mode(self.mode)

    @property
    def time_variable(self) -> str:
        """Name of the per-footprint time coordinate in the written product."""
        return fmatch_time_variable(self.mode)


def _cam_cloud_fraction_in_percent(cf_dataset: xr.Dataset, *, input_name: str, product: str, runner: str) -> np.ndarray:
    """Check that a Camera Cloud Fraction input's ``cam_cloud_fraction`` is a fraction and convert it to percent.

    Parameters
    ----------
    cf_dataset : xarray.Dataset
        An open CF-CAM or CF-CAM-CAMTIME dataset that has a ``cam_cloud_fraction`` variable.
    input_name : str
        The input file's name, for the error message.
    product : str
        The input's product, ``"CF-CAM"`` or ``"CF-CAM-CAMTIME"``, for the error message.
    runner : str
        The FMATCH runner reading it, ``"FMATCH-CAM"`` or ``"FMATCH-CAM-CAMTIME"``, for the error message.

    Returns
    -------
    numpy.ndarray
        The ``float32`` cloud fraction in percent, in the variable's shape; ``NaN`` where the input wrote fill.

    Raises
    ------
    FmatchInputError
        If ``cam_cloud_fraction`` does not state ``units`` ``"1"``.
    """
    units = cf_dataset[CF_CAM_CLOUD_FRACTION_VARIABLE].attrs.get("units")
    if units != CF_CAM_CLOUD_FRACTION_UNITS:
        raise FmatchInputError(
            f"{product} input {input_name} states units {units!r} for {CF_CAM_CLOUD_FRACTION_VARIABLE}, so {runner} "
            "cannot convert it to the percent Cloud_Fraction_Camera is written in. Regenerate the input with the "
            f"Camera Cloud Fraction algorithm so the variable's units attribute is {CF_CAM_CLOUD_FRACTION_UNITS!r}, "
            "a fraction."
        )
    return np.asarray(cf_dataset[CF_CAM_CLOUD_FRACTION_VARIABLE].values, dtype=np.float32) * np.float32(100.0)


def _load_camtime_footprints(
    input_path: str | Path | S3Path, *, with_cloud_fraction: bool
) -> tuple[list[PseudoFootprint], np.ndarray | None]:
    """Read the pseudo-footprints, and optionally their cloud fraction, from a CF-CAM-CAMTIME file.

    The cloud fraction is flattened with the same real-cell mask as the footprints, so it aligns 1:1 with them.

    Parameters
    ----------
    input_path : str | pathlib.Path | cloudpathlib.S3Path
        Path to a CF-CAM-CAMTIME NetCDF file, local or in S3.
    with_cloud_fraction : bool
        Whether to read ``cam_cloud_fraction`` as well (FMATCH-CAM-CAMTIME); otherwise it is left unread.

    Returns
    -------
    tuple[list[PseudoFootprint], numpy.ndarray | None]
        The pseudo-footprints and their per-footprint ``cloud_fraction_camera`` values in percent, or ``None`` when
        ``with_cloud_fraction`` is false.

    Raises
    ------
    FmatchInputError
        If the file lacks a variable needed to read the pseudo-footprints, or ``with_cloud_fraction`` is true and the
        file has no ``cam_cloud_fraction`` variable or its ``cam_cloud_fraction`` does not state ``units`` ``"1"``.
    """
    with smart_open(input_path) as handle, xr.open_dataset(handle, engine="h5netcdf") as cf_dataset:
        footprints = pseudofootprints_from_camtime_dataset(cf_dataset)
        if not with_cloud_fraction:
            return footprints, None
        input_name = AnyPath(input_path).name
        if CF_CAM_CLOUD_FRACTION_VARIABLE not in cf_dataset:
            raise FmatchInputError(
                f"CF-CAM-CAMTIME input {input_name} has no {CF_CAM_CLOUD_FRACTION_VARIABLE} variable, which "
                "FMATCH-CAM-CAMTIME writes as cloud_fraction_camera. Regenerate the input with the Camera Cloud "
                f"Fraction algorithm so it carries {CF_CAM_CLOUD_FRACTION_VARIABLE}."
            )
        cloud_fraction_percent = _cam_cloud_fraction_in_percent(
            cf_dataset, input_name=input_name, product="CF-CAM-CAMTIME", runner="FMATCH-CAM-CAMTIME"
        )
        # Boolean-mask indexing returns row-major order, matching the reconstruction order.
        cloud_fraction_camera = cloud_fraction_percent[camtime_real_cell_mask(cf_dataset)]
    return footprints, cloud_fraction_camera


# --- Per-variant runner configs ------------------------------------------------------------------------------------
#
# Each config below is a complete FMATCH runner. The comment on each records the domain rationale for its parameter
# choices (latency rank, active reader set, cloud-fraction source); the shared engine (run_algorithm and friends) is
# otherwise identical across all four.

# FMATCH-CAM (radiometer timescale): the lowest-latency (camera / near-real-time) product; runs continuously from
# mission start. Input is the L1B RAD-4CH product; the required cloud fraction comes from CF-CAM (also radiometer
# timescale). No RBSP-sourced readers are active at its latency rank.
CAM_CONFIG = FmatchRunnerConfig(
    mode=OperationalMode.CAM,
    input_product_id=DataProductIdentifier.l1b_rad,
    cloud_fraction_product_id=DataProductIdentifier.l2_cf_cam,
    log_prefix="fmatch_cam",
)

# FMATCH-CAM-CAMTIME (camera timescale): the camera-timescale near-real-time product. Its input is CF-CAM-CAMTIME,
# which carries the pseudo-footprints and the cloud fraction, and the run reads both.
CAM_CAMTIME_CONFIG = FmatchRunnerConfig(
    mode=OperationalMode.CAM_CAMTIME,
    input_product_id=DataProductIdentifier.l2_cf_cam_camtime,
    cloud_fraction_product_id=None,  # bundled in input_product_id (CF-CAM-CAMTIME)
    log_prefix="fmatch_cam_camtime",
    reads_camtime_cloud_fraction=True,
)

# FMATCH-IMAGER (radiometer timescale): the RBSP Climate Quality product -- the highest latency rank of the
# radiometer-timed modes and thus the largest active reader set (CLDPIX and CERES SSF + ERA5 single/pressure + VIIRS).
# It declares no cloud_fraction_camera (cloud info comes from the imager readers), so it takes no cloud-fraction input.
IMAGER_CONFIG = FmatchRunnerConfig(
    mode=OperationalMode.IMAGER,
    input_product_id=DataProductIdentifier.l1b_rad,
    cloud_fraction_product_id=None,
    log_prefix="fmatch_imager",
)

# FMATCH-IMAGER-CAMTIME (camera timescale): the RBSP Climate Quality camera-timescale product; requires RBSP inputs so
# it does not run during the first operational year, and is produced from mission start by reprocessing once they
# exist. Like CAM-CAMTIME it reads its pseudo-footprints from
# CF-CAM-CAMTIME, but it declares no cloud_fraction_camera (cloud info comes from the imager readers), so the run
# leaves the cloud fraction unread.
IMAGER_CAMTIME_CONFIG = FmatchRunnerConfig(
    mode=OperationalMode.IMAGER_CAMTIME,
    input_product_id=DataProductIdentifier.l2_cf_cam_camtime,
    cloud_fraction_product_id=None,
    log_prefix="fmatch_imager_camtime",
)

# Registry of every FMATCH runner, keyed by the processing step that writes its product. The input manifest's
# configuration["processing_step_id"] (or --processing_step_id) selects the entry. Adding a variant is one config
# plus one entry.
RUNNER_CONFIGS: dict[ProcessingStepIdentifier, FmatchRunnerConfig] = {
    ProcessingStepIdentifier.aux_fmatch_cam: CAM_CONFIG,
    ProcessingStepIdentifier.aux_fmatch_cam_camtime: CAM_CAMTIME_CONFIG,
    ProcessingStepIdentifier.aux_fmatch_imager: IMAGER_CONFIG,
    ProcessingStepIdentifier.aux_fmatch_imager_camtime: IMAGER_CAMTIME_CONFIG,
}


def resolve_runner_config(
    manifest: Manifest, processing_step_id: str | ProcessingStepIdentifier | None = None
) -> FmatchRunnerConfig:
    """Select the FMATCH runner config for the processing step a run is for.

    The step comes from the input manifest's ``configuration["processing_step_id"]``, from ``processing_step_id``
    (the ``--processing_step_id`` command-line option), or from both when they agree.

    Parameters
    ----------
    manifest : Manifest
        The run's input manifest.
    processing_step_id : str | ProcessingStepIdentifier, optional
        The processing step given outside the manifest, as a ``ProcessingStepIdentifier`` or its value (e.g.
        ``"aux-fmatch-cam"``).

    Returns
    -------
    FmatchRunnerConfig
        The ``RUNNER_CONFIGS`` entry for the step.

    Raises
    ------
    ProcessingStepIdMismatchError
        If the manifest and ``processing_step_id`` both name a step and the two differ.
    ValueError
        If neither names a step, or the step named is not one of the FMATCH processing steps.
    """
    return RUNNER_CONFIGS[resolve_processing_step_id(manifest, processing_step_id, RUNNER_CONFIGS, "FMATCH")]


def fmatch_cli_handler(parsed_args: argparse.Namespace) -> Path | S3Path:
    """Run the FMATCH variant an input manifest is for.

    Parameters
    ----------
    parsed_args : argparse.Namespace
        Parsed CLI arguments. Uses ``parsed_args.manifest`` (the input manifest path) and
        ``parsed_args.processing_step_id`` (the ``--processing_step_id`` option, or ``None``).

    Returns
    -------
    pathlib.Path | cloudpathlib.S3Path
        Path to the written output manifest file.

    Raises
    ------
    ProcessingStepIdMismatchError
        If the manifest and ``--processing_step_id`` name different processing steps.
    ValueError
        If neither names an FMATCH processing step, or for any condition :func:`run_algorithm` raises it for.
    """
    return run_algorithm(AnyPath(parsed_args.manifest), parsed_args.processing_step_id)


def run_algorithm(
    manifest_path: Path | S3Path, processing_step_id: str | ProcessingStepIdentifier | None = None
) -> Path | S3Path:
    """Run a FMATCH processing workflow from an input manifest.

    Parameters
    ----------
    manifest_path : Path | S3Path
        Path to the input manifest file listing the input file(s) and the ancillary granules.
    processing_step_id : str | ProcessingStepIdentifier, optional
        The FMATCH processing step to run, when the manifest's ``configuration["processing_step_id"]`` does not name
        it; see :func:`resolve_runner_config`.

    Returns
    -------
    Path | S3Path
        Path to the written output manifest file.

    Raises
    ------
    ProcessingStepIdMismatchError
        If the manifest and ``processing_step_id`` name different processing steps.
    FmatchInputError
        If a file in the manifest has a name that does not parse as a data product filename; if the manifest lists
        no file of the runner's input product, or input files of more than one day; if a FMATCH-CAM manifest lists no
        CF-CAM input; if it lists no granule of the product of a reader the mode uses, or, for a reader that reads one
        granule a day, none or several for the run's day; if a version archive is not its reader's only granule or does not
        hold one release of its product's files; if an ancillary granule is dated outside its reader's window; if a
        CF-CAM or CF-CAM-CAMTIME input lacks a variable FMATCH reads from it; or if a CF-CAM or CF-CAM-CAMTIME input's
        ``cam_cloud_fraction`` does not state ``units`` ``"1"``.
    ValueError
        If no FMATCH processing step is named; if ``PROCESSING_PATH`` is not set; if an L1B input has no usable
        footprints; or if an ancillary granule's metadata does not give its time span.
    CloudFractionTimeMismatchError
        If the CF-CAM rows do not line up with an L1B input's footprints.
    """
    # Step 1: Read the input manifest and select the runner it is for.
    input_manifest = Manifest.from_file(AnyPath(manifest_path))
    config = resolve_runner_config(input_manifest, processing_step_id)
    configure_task_logging(f"{config.log_prefix}_{datetime.now(UTC)}")
    logger.info(
        {
            "msg": "Step 1: Read the input manifest",
            "mode": config.mode.value,
            "manifest": input_manifest.model_dump(mode="json"),
        }
    )

    dropbox_path = os.getenv("PROCESSING_PATH")
    if not dropbox_path:
        raise ValueError("PROCESSING_PATH environment variable is not set")

    # Step 2: Sort the manifest's files by product, and collect the input file(s), whose names give the run's day.
    files_by_product = manifest_files_by_product_id(input_manifest)
    input_label = config.input_product_id.value
    logger.info("Step 2: Collecting %s input files from the manifest", input_label)
    input_file_paths = files_by_product.get(config.input_product_id, [])
    if not input_file_paths:
        raise FmatchInputError(
            f"The input manifest lists no {input_label} file, which {config.mode.value} reads its footprints from. "
            f"Add the {input_label} file(s) for the run to the input manifest's files."
        )
    day = processing_day(input_file_paths)

    # Step 3: Locate the ancillary granules of this mode's readers for the run's day.
    logger.info("Step 3: Locating ancillary inputs for %s", day.isoformat())
    ancillary_inputs = ancillary_inputs_by_reader(files_by_product, config.mode, day)
    granule_names_by_reader = {key: [AnyPath(path).name for path in paths] for key, paths in ancillary_inputs.items()}
    logger.info({"msg": "Ancillary inputs", "granules": granule_names_by_reader})
    ancillary_granule_names = [name for names in granule_names_by_reader.values() for name in names]

    # The CF-CAM inputs are read once here and matched to each L1B input below.
    cloud_fraction = None
    if config.cloud_fraction_product_id is not None:
        cloud_fraction = load_cf_cam_cloud_fraction(files_by_product.get(config.cloud_fraction_product_id, []))

    # Step 4: Run footprint matching and write data products. S3 ancillary granules are copied to local disk once for
    # the whole run, because the readers (and the aggregation's worker processes) open real files.
    logger.info("Step 4: Running footprint matching and writing data products")
    output_data_file_paths: list[LiberaDataProductFilename] = []
    with tempfile.TemporaryDirectory(prefix="fmatch-ancillary-") as ancillary_dir:
        local_ancillary_inputs = _materialize_ancillary_inputs(ancillary_inputs, Path(ancillary_dir))
        for input_file_path in input_file_paths:
            output_file = create_and_write_data_product(
                input_file_path=input_file_path,
                output_path=dropbox_path,
                config=config,
                cloud_fraction=cloud_fraction,
                ancillary_inputs=local_ancillary_inputs,
                ancillary_granule_names=ancillary_granule_names,
            )
            output_data_file_paths.append(output_file)

    # Step 5: Create the output manifest from the input manifest.
    logger.info("Step 5: Creating the output manifest")
    output_manifest = Manifest.output_manifest_from_input_manifest(input_manifest)

    # Step 6: Register the written data product file(s) on the output manifest.
    logger.info(
        {
            "msg": "Step 6: Adding data files to the output manifest",
            "files": [str(output_file.path) for output_file in output_data_file_paths],
        }
    )
    output_manifest.add_files(*[output_file.path for output_file in output_data_file_paths])

    # Step 7: Write the output manifest to the dropbox.
    logger.info("Step 7: Writing the output manifest")
    output_manifest_filepath = output_manifest.write(dropbox_path)
    logger.info({"msg": "Output manifest written", "path": str(output_manifest_filepath)})

    return output_manifest_filepath


def load_cf_cam_cloud_fraction(cf_cam_file_paths: list[str] | list[Path]) -> RadiometerCloudFraction:
    """Read the cloud fraction of every CF-CAM file of a run, keyed by radiometer time.

    The files are read once and their rows combined, so a run with several L1B inputs matches each against the same
    values (see :meth:`RadiometerCloudFraction.values_for`). The cloud fraction is read from ``cam_cloud_fraction``
    and converted from the fraction its ``units`` attribute must state (``"1"``) to percent; its ``_FillValue`` reads
    as ``NaN``.

    Parameters
    ----------
    cf_cam_file_paths : list[str] | list[pathlib.Path]
        Paths (local or S3) to the CF-CAM files selected from the input manifest.

    Returns
    -------
    RadiometerCloudFraction
        The combined cloud fraction in percent, sorted by radiometer time.

    Raises
    ------
    FmatchInputError
        If ``cf_cam_file_paths`` is empty, since FMATCH-CAM writes the CF-CAM cloud fraction and cannot run without
        it, if a file lacks ``cam_cloud_fraction`` or ``radiometer_time``, or if its ``cam_cloud_fraction`` does not
        state ``units`` ``"1"``.
    CloudFractionTimeMismatchError
        If two CF-CAM rows share a radiometer time, which leaves the footprint's cloud fraction ambiguous.
    """
    if not cf_cam_file_paths:
        raise FmatchInputError(
            "The input manifest lists no CF-CAM product, which FMATCH-CAM requires for Cloud_Fraction_Camera. Add "
            "the CF-CAM file(s) generated from the run's L1B RAD-4CH input to the input manifest."
        )
    times: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for path in cf_cam_file_paths:
        with smart_open(path) as handle, xr.open_dataset(handle, engine="h5netcdf") as cf_dataset:
            missing = [
                name for name in (CF_CAM_TIME_VARIABLE, CF_CAM_CLOUD_FRACTION_VARIABLE) if name not in cf_dataset
            ]
            if missing:
                raise FmatchInputError(
                    f"CF-CAM input {AnyPath(path).name} has no {', '.join(missing)} variable, which FMATCH-CAM reads "
                    "Cloud_Fraction_Camera from. Regenerate the input with the Camera Cloud Fraction algorithm so it "
                    f"carries {CF_CAM_TIME_VARIABLE} and {CF_CAM_CLOUD_FRACTION_VARIABLE}."
                )
            times.append(np.asarray(cf_dataset[CF_CAM_TIME_VARIABLE].values, dtype="datetime64[ns]"))
            values.append(
                _cam_cloud_fraction_in_percent(
                    cf_dataset, input_name=AnyPath(path).name, product="CF-CAM", runner="FMATCH-CAM"
                )
            )

    all_times = np.concatenate(times)
    order = np.argsort(all_times, kind="stable")
    all_times = all_times[order]
    duplicated = all_times[1:] == all_times[:-1]
    file_names = tuple(AnyPath(path).name for path in cf_cam_file_paths)
    if duplicated.any():
        raise CloudFractionTimeMismatchError(
            f"{int(duplicated.sum())} CF-CAM radiometer time(s) appear more than once across {', '.join(file_names)} "
            f"(first {all_times[1:][duplicated][0]}), so their footprints' cloud fraction is ambiguous. List each "
            "CF-CAM granule in the input manifest once, and only granules whose time ranges do not overlap."
        )
    logger.info("Read %d CF-CAM cloud fraction row(s) from %d file(s)", all_times.size, len(file_names))
    return RadiometerCloudFraction(
        radiometer_time=all_times,
        cloud_fraction=np.concatenate(values)[order],
        file_names=file_names,
    )


def processing_day(input_file_paths: Sequence[str]) -> date:
    """Return the UTC day a run processes: the applicable date its input files share.

    Parameters
    ----------
    input_file_paths : collections.abc.Sequence[str]
        The run's input files (local paths or S3 urls) of its input product, from
        :func:`manifest_files_by_product_id`.

    Returns
    -------
    datetime.date
        The applicable date of every input file.

    Raises
    ------
    FmatchInputError
        If an input file is not named as a Libera data product, or the input files' applicable dates differ.
    """
    days: dict[str, date] = {}
    for path in input_file_paths:
        name = AnyPath(path).name
        parsed = AbstractValidFilename.from_file_path(path)
        if not isinstance(parsed, LiberaDataProductFilename):
            raise FmatchInputError(
                f"The input file {name} is a {type(parsed).__name__}, not a Libera data product, so it gives the run "
                "no day. List only the run's Libera input file(s) as its input product."
            )
        days[name] = parsed.applicable_date
    if len(set(days.values())) > 1:
        listed = ", ".join(f"{name} ({day.isoformat()})" for name, day in days.items())
        raise FmatchInputError(
            f"The input manifest lists input files of more than one day: {listed}. A run matches one day's footprints "
            "against that day's ancillary granules, so list one day's input files per input manifest."
        )
    return next(iter(days.values()))


def ancillary_inputs_by_reader(
    files_by_product: dict[DataProductIdentifier, list[str]], mode: OperationalMode, day: date
) -> dict[str, list[Path | S3Path]]:
    """Map each reader active for ``mode`` to the manifest's granules of the product it reads.

    Each reader reads one ancillary product, its ``PRODUCT_ID``. A manifest may list a daily or hourly product's
    granules for the days either side of the run's day as well as the day itself. A reader whose
    ``GRANULE_DATE_WINDOW`` is zero days (NISE and VIIRS AOD) reads the one granule of the run's day, so it is given
    only the granule whose name gives ``day`` as its applicable date. Every other reader is given every granule of its
    product, and its granules are date-checked against the footprints later
    (:func:`check_ancillary_granule_dates`). Granules are kept in manifest order, and granules of products no active
    reader reads are not used.

    Parameters
    ----------
    files_by_product : dict[DataProductIdentifier, list[str]]
        The manifest's files by product, from :func:`manifest_files_by_product_id`.
    mode : OperationalMode
        The FMATCH operational mode being run, which sets the active readers.
    day : datetime.date
        The UTC day the run processes, from :func:`processing_day`.

    Returns
    -------
    dict[str, list[pathlib.Path | cloudpathlib.S3Path]]
        Reader key to its granules, local or S3, sorted by reader key.

    Raises
    ------
    FmatchInputError
        If the manifest lists no granule of the product of one or more active readers; lists granules of a
        zero-window reader's product but none for ``day``; or lists several for ``day``.
    TypeError
        If a zero-window reader's product is not named by a
        :class:`~libera_utils.io.filenaming.DailyAncillaryDataProductFilename`, so its granules give no day.
    """
    ancillary_inputs: dict[str, list[Path | S3Path]] = {}
    missing: list[str] = []
    for reader_key in sorted(ReaderRegistry.get_readers_for_mode(mode)):
        reader = ReaderRegistry.get(reader_key)
        product_id = reader.PRODUCT_ID
        granules = files_by_product.get(product_id, [])
        if not granules:
            missing.append(f"{product_id.value} (reader {reader_key})")
        elif reader.GRANULE_DATE_WINDOW == np.timedelta64(0, "D"):
            granules = _granules_of_day(granules, reader_key, day)
            if not granules:
                missing.append(f"{product_id.value} for {day.isoformat()} (reader {reader_key})")
        ancillary_inputs[reader_key] = [AnyPath(granule) for granule in granules]
    if missing:
        raise FmatchInputError(
            f"The input manifest lists no granule of {', '.join(missing)}, which {mode.value} reads. Add the "
            "granule(s) of each to the manifest's files."
        )
    return ancillary_inputs


def _granules_of_day(granules: list[str], reader_key: str, day: date) -> list[str]:
    """Return the granules whose names give ``day`` as their applicable date: none or one.

    Parameters
    ----------
    granules : list[str]
        The manifest's granules of a zero-window reader's product.
    reader_key : str
        The reader's registry key, for messages.
    day : datetime.date
        The UTC day the run processes.

    Returns
    -------
    list[str]
        The granule of ``day``, or an empty list when the manifest lists none.

    Raises
    ------
    FmatchInputError
        If the manifest lists more than one granule for ``day``.
    TypeError
        If a granule's name is not a :class:`~libera_utils.io.filenaming.DailyAncillaryDataProductFilename`.
    """
    of_day: list[str] = []
    for granule in granules:
        parsed = AbstractValidFilename.from_file_path(granule)
        if not isinstance(parsed, DailyAncillaryDataProductFilename):
            raise TypeError(
                f"Reader {reader_key!r} has a GRANULE_DATE_WINDOW of zero days, so the run gives it the granule of its "
                f"day, but {AnyPath(granule).name} is a {type(parsed).__name__}, whose name gives no applicable date. "
                "Give the reader a nonzero window, or a product named by a DailyAncillaryDataProductFilename."
            )
        if parsed.applicable_date == day:
            of_day.append(granule)
    if len(of_day) > 1:
        raise FmatchInputError(
            f"The input manifest lists {len(of_day)} granules for {day.isoformat()} of the product reader "
            f"{reader_key!r} reads one granule a day of: {', '.join(AnyPath(granule).name for granule in of_day)}. "
            "List only the granule to use for that day."
        )
    logger.info("Reader %r: the granule for %s, of %d listed", reader_key, day.isoformat(), len(granules))
    return of_day


def _materialize_ancillary_inputs(
    ancillary_inputs: dict[str, list[Path | S3Path]], local_dir: Path
) -> dict[str, list[Path]]:
    """Copy every S3 ancillary granule to local disk, and unpack every version archive, where the readers can open
    them.

    Local granules are passed through unchanged; each S3 granule is copied to ``local_dir/<reader key>/<name>``. A
    version archive (:class:`~libera_utils.io.filenaming.AncillaryVersionArchiveFilename`, the zip holding every
    file of one version of IGBP) is replaced by the product's files it holds, unpacked to ``local_dir/<reader key>/``
    (see :func:`_unpack_version_archive`); the local copy of an S3 archive is deleted once unpacked. An archive must
    be its reader's only granule, which is checked for every reader before any granule is copied.

    Parameters
    ----------
    ancillary_inputs : dict[str, list[pathlib.Path | cloudpathlib.S3Path]]
        Reader key to its granules, from :func:`ancillary_inputs_by_reader`.
    local_dir : pathlib.Path
        Directory the S3 granules are copied and the archives unpacked under. It must outlive every use of the
        returned paths.

    Returns
    -------
    dict[str, list[pathlib.Path]]
        The same mapping with every granule a local path, and each archive replaced by the files it holds.

    Raises
    ------
    FmatchInputError
        If a reader is given a version archive alongside any other granule, or an archive cannot be unpacked to one
        version's files (see :func:`_unpack_version_archive`).
    """
    archive_readers: set[str] = set()
    for reader_key, granules in ancillary_inputs.items():
        archives = [archive.path.name for archive in map(_version_archive, granules) if archive is not None]
        if archives and len(granules) > 1:
            raise FmatchInputError(
                f"Ancillary source {reader_key!r} is given version archive(s) {archives} among {len(granules)} "
                "granules, but an archive holds every file of one version and must be the reader's only granule. List "
                "one archive for it."
            )
        if archives:
            archive_readers.add(reader_key)

    local_inputs: dict[str, list[Path]] = {}
    for reader_key, granules in ancillary_inputs.items():
        reader_dir = local_dir / reader_key
        local_granules: list[Path] = []
        for granule in granules:
            if is_s3(granule):
                local_granule = reader_dir / AnyPath(granule).name
                reader_dir.mkdir(parents=True, exist_ok=True)
                smart_copy_file(granule, local_granule)
            else:
                local_granule = Path(str(granule))
            local_granules.append(local_granule)
        if reader_key in archive_readers:
            local_inputs[reader_key] = _unpack_version_archive(
                local_granules[0], reader_dir, delete_after=is_s3(granules[0])
            )
        else:
            local_inputs[reader_key] = local_granules
    return local_inputs


def _version_archive(granule: Path | S3Path) -> AncillaryVersionArchiveFilename | None:
    """Return the granule's name parsed as a version archive, or ``None`` if it is not one.

    Parameters
    ----------
    granule : pathlib.Path | cloudpathlib.S3Path
        An ancillary granule, local or in S3.

    Returns
    -------
    libera_utils.io.filenaming.AncillaryVersionArchiveFilename | None
        The parsed archive name, or ``None`` for any other granule.
    """
    try:
        return AncillaryVersionArchiveFilename(granule)
    except ValueError:
        return None


def _unpack_version_archive(local_archive: Path, out_dir: Path, *, delete_after: bool) -> list[Path]:
    """Unpack the product's files from a local version archive into one directory.

    A file in the archive is unpacked when its name, wherever it sits in the zip, is one of the product's
    (:meth:`~libera_utils.io.filenaming.AncillaryVersionArchiveFilename.member_filename`), and is written under
    that name alone, never its path in the zip. Any other file, such as a README or a browse image, is skipped.

    Parameters
    ----------
    local_archive : pathlib.Path
        The archive on local disk, named as
        :class:`~libera_utils.io.filenaming.AncillaryVersionArchiveFilename` accepts.
    out_dir : pathlib.Path
        Directory the files are unpacked into. It is created if missing.
    delete_after : bool
        Whether to delete ``local_archive`` once it is unpacked, or fails to unpack: true for the run's own copy of an
        S3 archive, so the run holds one local copy of the files, and false for an archive the run was given locally.

    Returns
    -------
    list[pathlib.Path]
        The unpacked files, sorted by name.

    Raises
    ------
    FmatchInputError
        If the archive is not a zip, holds none of the product's files, holds a file in the product's form whose
        fields do not parse, holds two of the product's files with one name, holds files of more than one release
        (collection, or map year where the name gives one), or is an IGBP archive whose tiles are not of the
        collection and map year its name gives.
    """
    archive = AncillaryVersionArchiveFilename(local_archive)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(local_archive) as zip_file:
            members = {}
            for info in zip_file.infolist():
                if info.is_dir():
                    continue
                try:
                    member = archive.member_filename(info.filename)
                except ValueError as err:
                    raise FmatchInputError(
                        f"Version archive {archive.path.name} holds {info.filename}, named as a "
                        f"{archive.data_product_id} file but with a field that does not parse ({err}). Rebuild the "
                        "archive from the provider's files as named upstream."
                    ) from err
                if member is None:
                    continue
                name = member.path.name
                if name in members:
                    raise FmatchInputError(
                        f"Version archive {archive.path.name} holds {name} twice. Rebuild it with one copy of each "
                        f"{archive.data_product_id} file."
                    )
                members[name] = (info, member)
            if not members:
                raise FmatchInputError(
                    f"Version archive {archive.path.name} holds no {archive.data_product_id} file named as "
                    f"{ANCILLARY_ARCHIVE_MEMBER_CLASSES[archive.data_product_id].__name__} accepts. Rebuild it from "
                    "the provider's files."
                )
            releases = {
                (member.filename_parts.version, getattr(member.filename_parts, "acquisition_date", None))
                for _, member in members.values()
            }
            if len(releases) > 1:
                raise FmatchInputError(
                    f"Version archive {archive.path.name} holds {archive.data_product_id} files of more than one "
                    f"release (collection and map date): {sorted(releases, key=str)}. Rebuild it from one release."
                )
            named_map_year = archive.filename_parts.map_year
            if named_map_year is not None:
                ((collection, map_date),) = releases
                if (collection, map_date.year) != (archive.filename_parts.collection, named_map_year):
                    raise FmatchInputError(
                        f"Version archive {archive.path.name} is named for collection "
                        f"{archive.filename_parts.collection}, map year {named_map_year}, but holds tiles of "
                        f"collection {collection}, map year {map_date.year}. Rebuild it from the tiles its name "
                        "gives, or rename it for the tiles it holds."
                    )
            unpacked = []
            for name, (info, _) in sorted(members.items()):
                target = out_dir / name
                with zip_file.open(info) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                unpacked.append(target)
            skipped = len(zip_file.infolist()) - len(unpacked)
    except zipfile.BadZipFile as err:
        raise FmatchInputError(
            f"Version archive {archive.path.name} is not a readable zip file ({err}). Replace it with the archive "
            "as ingested."
        ) from err
    finally:
        if delete_after:
            local_archive.unlink(missing_ok=True)
    logger.info(
        {
            "msg": "Unpacked version archive",
            "archive": archive.path.name,
            "files": len(unpacked),
            "skipped": skipped,
        }
    )
    return unpacked


def run_footprint_matching(
    input_file_path: str | Path | S3Path,
    config: FmatchRunnerConfig,
) -> tuple[list[PseudoFootprint] | dict[str, np.ndarray], np.ndarray | None]:
    """Read one input file and produce this mode's footprint assembly inputs.

    A camera-timescale mode returns the pseudo-footprints read from its CF-CAM-CAMTIME input and their cloud
    fraction (``None`` for IMAGER-CAMTIME); a radiometer-timescale mode returns the L1B pass-through arrays and ``None``.

    Parameters
    ----------
    input_file_path : str | pathlib.Path | cloudpathlib.S3Path
        Path (local or S3) to this mode's input file: the CF-CAM-CAMTIME product for camera-timescale
        modes, the L1B Daily radiometer file for radiometer-timescale modes.
    config : FmatchRunnerConfig
        Runner parameters supplying the operational mode.

    Returns
    -------
    tuple[list[PseudoFootprint] | dict[str, np.ndarray], np.ndarray | None]
        The mode's assembly inputs (footprints or L1B pass-through dict) and the per-footprint
        ``cloud_fraction_camera`` values (or ``None``), ready to hand to
        :func:`~libera_utils.footprint_matching.product.write_fmatch_product`.

    Raises
    ------
    ValueError
        If a radiometer-timescale L1B file has no usable footprints (raised by :func:`load_l1b_radiometer_inputs`).
    FmatchInputError
        If a camera-timescale input lacks a variable needed to read the pseudo-footprints, or a FMATCH-CAM-CAMTIME
        input has no ``cam_cloud_fraction`` or one that does not state ``units`` ``"1"``.
    """
    if config.is_camera_timescale:
        footprints, cloud_fraction_camera = _load_camtime_footprints(
            input_file_path, with_cloud_fraction=config.reads_camtime_cloud_fraction
        )
        logger.info("Loaded %d camera pseudo-footprints", len(footprints))
        return footprints, cloud_fraction_camera

    logger.info("Reading L1B radiometer pass-through inputs from %s", input_file_path)
    l1b_inputs = load_l1b_radiometer_inputs(input_file_path)
    logger.info("Read %d radiometer footprints", len(l1b_inputs[config.time_variable]))
    return l1b_inputs, None


def _format_utc(time: np.datetime64) -> str:
    """Format a UTC instant to the second, for messages."""
    return f"{np.datetime_as_string(np.datetime64(time, 'ns'), unit='s')}Z"


def check_ancillary_granule_dates(source_file_paths: dict[str, list[Path]], footprint_time: np.ndarray) -> None:
    """Reject the ancillary granules dated outside their reader's window around the input's footprint times.

    Each reader reports the span a granule covers from the granule's own metadata
    (:meth:`~libera_utils.footprint_matching.readers.base.AncillaryReader.granule_span`) and declares a
    ``GRANULE_DATE_WINDOW``. A granule is accepted when its span overlaps the open interval
    ``(t_min - window, t_max + window)``, where ``t_min`` and ``t_max`` are the earliest and latest footprint time;
    a granule that only touches an end of that interval is rejected, since a daily granule's span ends at the next
    midnight. A reader whose window is ``None`` (IGBP's annual map) is not checked. The check does not choose which
    granule a reader reads.

    Parameters
    ----------
    source_file_paths : dict[str, list[pathlib.Path]]
        Reader key to its local granules, as :func:`create_and_write_data_product` hands them to the readers.
    footprint_time : numpy.ndarray
        The input's footprint times, UTC ``datetime64`` (any unit; compared as ``datetime64[ns]``): the
        ``RADIOMETER_TIME`` of a radiometer-timescale input, or the pseudo-footprints' ``CAMERA_TIME`` of a
        camera-timescale input. NaT entries are ignored; with no valid time there is nothing to date the granules
        against and nothing is checked.

    Raises
    ------
    FmatchInputError
        If any granule is dated outside its reader's window. The message names every such granule with its reader and
        span, the input's footprint time range, and the range each reader's granules must overlap.
    KeyError
        If a key of ``source_file_paths`` names no registered reader.
    ValueError
        If a granule's metadata does not give its span (raised by the reader's ``granule_span``).
    """
    times = np.asarray(footprint_time).astype("datetime64[ns]")
    times = times[~np.isnat(times)]
    if times.size == 0:
        return
    t_min, t_max = times.min(), times.max()
    outside: list[str] = []
    for reader_key, paths in source_file_paths.items():
        reader = ReaderRegistry.get(reader_key)
        window = reader.GRANULE_DATE_WINDOW
        if window is None:
            continue
        low, high = t_min - window, t_max + window
        for path in paths:
            start, end = (np.datetime64(t, "ns") for t in reader.granule_span(path))
            if end <= low or start >= high:
                outside.append(
                    f"{reader_key}: {path.name} covers {_format_utc(start)} to {_format_utc(end)}, but "
                    f"{reader_key} granules must overlap {_format_utc(low)} to {_format_utc(high)} (window "
                    f"{window.astype('timedelta64[h]')} either side)"
                )
    if outside:
        listing = "\n".join(f"  - {line}" for line in outside)
        raise FmatchInputError(
            f"{len(outside)} ancillary granule(s) are dated outside their reader's window around the Libera input's "
            f"footprint times, {_format_utc(t_min)} to {_format_utc(t_max)}, so their values would be applied to the "
            f"wrong day:\n{listing}\nList in the input manifest's files, instead of these, granules that overlap the "
            "range given for each reader."
        )


def create_and_write_data_product(
    input_file_path: str | Path | S3Path,
    output_path: str | Path | S3Path,
    config: FmatchRunnerConfig,
    ancillary_inputs: dict[str, list[Path]],
    cloud_fraction: RadiometerCloudFraction | None = None,
    *,
    ancillary_granule_names: list[str],
) -> LiberaDataProductFilename:
    """Run footprint matching on one input file and write the FMATCH data product.

    A camera-timescale product is written unmatched: its pseudo-footprints carry no spacecraft ephemeris to size the
    PSF from, so the ancillary granules are date-checked but not read, every external variable and
    ``PSF_Coverage_Fraction`` is fill, and every footprint carries the ``NOT_MATCHED`` ``Quality_Flag`` bit (see
    :func:`~libera_utils.footprint_matching.product.write_fmatch_product`).

    Parameters
    ----------
    input_file_path : str | pathlib.Path | cloudpathlib.S3Path
        Path (local or S3) to this mode's input file: the CF-CAM-CAMTIME product for camera-timescale
        modes, the L1B Daily radiometer file for radiometer-timescale modes.
    output_path : str | pathlib.Path | cloudpathlib.S3Path
        Directory / prefix in the processing dropbox where the product file is written.
    config : FmatchRunnerConfig
        Runner parameters supplying the mode and input products.
    ancillary_inputs : dict[str, list[pathlib.Path]]
        Reader key to its local granules, with any S3 granule copied to local disk and any version archive unpacked:
        at least one granule for every reader active for the mode.
    cloud_fraction : RadiometerCloudFraction, optional
        The CF-CAM cloud fraction from :func:`load_cf_cam_cloud_fraction`. Required when
        ``config.cloud_fraction_product_id`` is set (FMATCH-CAM), and must be ``None`` otherwise; the
        camera-timescale modes read their cloud fraction from ``input_file_path`` instead.
    ancillary_granule_names : list[str]
        Names of the ancillary granules as the input manifest lists them, a version archive under its own name rather
        than the files unpacked from it. A radiometer-timescale product records them in its provenance after the input
        file names; a camera-timescale product, which does not read them, does not.

    Returns
    -------
    LiberaDataProductFilename
        The written data product file, with a proper Libera filename.

    Raises
    ------
    FmatchInputError
        If a camera-timescale input lacks a variable needed to read the pseudo-footprints, a CF-CAM-CAMTIME input
        has no ``cam_cloud_fraction``, a CF-CAM or CF-CAM-CAMTIME input's ``cam_cloud_fraction`` does not state
        ``units`` ``"1"``, or an ancillary granule is dated outside its reader's window.
    CloudFractionTimeMismatchError
        If the CF-CAM rows do not line up with the L1B footprints (see
        :meth:`RadiometerCloudFraction.values_for`).
    ValueError
        If ``cloud_fraction`` is given for a mode that takes no CF-CAM input, or is ``None`` for a mode that requires
        it; for any condition :func:`run_footprint_matching` raises it for; or if an ancillary
        granule's metadata does not give its span (see :func:`check_ancillary_granule_dates`).

    Notes
    -----
    The external-reader aggregates (``igbp_surface_type``, ``era5_*``, ``ceres_ssf_*``,
    ``cldpix_*``, ...) and the ``psf_coverage_fraction`` and ``q_flags`` columns are computed by
    the PSF aggregation engine from ``ancillary_inputs`` for the radiometer-timescale modes. FMATCH-CAM's ``Cloud_Fraction_Camera``
    is the CF-CAM value of each footprint, fill where CF-CAM has none; the camera-timescale modes
    carry the cloud fraction from their CF-CAM-CAMTIME input.
    """
    if config.cloud_fraction_product_id is None and cloud_fraction is not None:
        raise ValueError(
            f"A CF-CAM cloud fraction was given, but {config.mode.value} takes no CF-CAM input: pass "
            "cloud_fraction=None."
        )
    if config.cloud_fraction_product_id is not None and cloud_fraction is None:
        raise ValueError(
            f"{config.mode.value} requires the CF-CAM cloud fraction for Cloud_Fraction_Camera: read the run's CF-CAM "
            "files with load_cf_cam_cloud_fraction and pass the result as cloud_fraction."
        )

    inputs, cloud_fraction_camera = run_footprint_matching(input_file_path, config)

    input_file_name = AnyPath(input_file_path).name
    # Provenance records every file that fed this product, so a written file names its own inputs.
    # TODO[LIBSDC-869]: pass these input granules to write_libera_data_product once it takes them, and stop building
    #  InputGranules here.
    provenance = [input_file_name]
    if cloud_fraction is not None:
        cloud_fraction_camera = cloud_fraction.values_for(
            inputs[FMATCH_RADIOMETER_TIME_COORDINATE], granule_time=inputs[L1B_GRANULE_TIME_KEY]
        )
        provenance.extend(cloud_fraction.file_names)

    if config.is_camera_timescale:
        footprint_time = np.array([footprint.time for footprint in inputs], dtype="datetime64[ns]")
    else:
        footprint_time = inputs[FMATCH_RADIOMETER_TIME_COORDINATE]
    check_ancillary_granule_dates(ancillary_inputs, footprint_time)
    if config.is_camera_timescale:
        # TODO[LIBSDC-943]: aggregate the ancillary granules once CF-CAM-CAMTIME carries the camera ephemeris.
        source_file_paths = None
        logger.warning(
            "Writing %s unmatched: the camera pseudo-footprints carry no spacecraft ephemeris to size the PSF from, so "
            "every external variable and PSF_Coverage_Fraction is fill and every footprint is flagged NOT_MATCHED. "
            "The ancillary granules were checked but not read.",
            config.mode.value,
        )
    else:
        source_file_paths = ancillary_inputs
        provenance.extend(ancillary_granule_names)
        logger.info("Aggregating external variables from %d ancillary source(s)", len(ancillary_inputs))

    logger.info("Writing %s data product for input %s", config.mode.value, input_file_name)
    output_file_path = write_fmatch_product(
        config.mode,
        inputs,
        output_path,
        algorithm_version=version(),
        input_files=",".join(provenance),
        cloud_fraction_camera=cloud_fraction_camera,
        source_file_paths=source_file_paths,
    )
    logger.info("Wrote %s data product to %s", output_file_path.data_product_id.value, output_file_path.path)
    return output_file_path


def manifest_files_by_product_id(manifest: Manifest) -> dict[DataProductIdentifier, list[str]]:
    """Group the files a manifest lists by the data product their names parse to.

    A runner receives one manifest listing every file staged for the processing step: its Libera inputs and the
    external ancillary granules, each named in a form
    :meth:`~libera_utils.io.filenaming.AbstractValidFilename.from_file_path` parses. Each file is parsed once here,
    and the runner looks its inputs up by product.

    Parameters
    ----------
    manifest : Manifest
        The manifest to inspect.

    Returns
    -------
    dict[DataProductIdentifier, list[str]]
        Each product listed to its files, in manifest order.

    Raises
    ------
    FmatchInputError
        If a file's name does not parse as a data product filename, Libera or ancillary, such as a loose MCD12Q1
        tile rather than its version archive.
    """
    files_by_product: dict[DataProductIdentifier, list[str]] = {}
    for filename in manifest.files:
        name = AnyPath(filename).name
        try:
            parsed = AbstractValidFilename.from_file_path(filename)
        except ValueError as error:
            raise FmatchInputError(
                f"The input manifest lists {name}, whose name does not parse as a Libera or ancillary data product "
                f"filename: {error} Rename the file to its product's form, or remove it from the manifest's files."
            ) from error
        if not isinstance(parsed, AbstractDataProductFilename):
            raise FmatchInputError(
                f"The input manifest lists {name}, a {type(parsed).__name__}, which is not a data product FMATCH "
                "reads. Remove it from the manifest's files."
            )
        logger.info("Recording %s file: %s", parsed.data_product_id.value, filename)
        files_by_product.setdefault(parsed.data_product_id, []).append(filename)
    return files_by_product


def load_l1b_radiometer_inputs(l1b_file: str | Path | S3Path) -> dict[str, np.ndarray]:
    """Read the per-footprint L1B inputs that FMATCH passes through verbatim.

    Pulls every quantity the FMATCH product contract takes straight from L1B Daily:
    the ``RADIOMETER_TIME`` coordinate plus all variables in
    ``L1B_PASSTHROUGH_VARIABLES``
    (footprint ``latitude``/``longitude`` and the solar/viewing zenith and
    relative-azimuth angles).

    Footprints with non-finite values are dropped. The L1B geolocation and angles are
    NaN wherever the boresight has no valid Earth intersection (e.g. the first samples
    of a file, and any gaps), and such rows carry no usable values. We keep only
    footprints where *every* pass-through variable is finite - a logical AND of the
    per-variable finite masks. In practice the geolocation and the "_Surface" angles
    share the same gaps, but AND-ing all of them is robust if they ever diverge.

    Parameters
    ----------
    l1b_file : str | pathlib.Path | cloudpathlib.S3Path
        Path to an L1B RAD-4CH NetCDF file, local or in S3.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping keyed by L1B variable name: ``"RADIOMETER_TIME"`` (datetime64[ns]) plus
        each name in ``L1B_PASSTHROUGH_VARIABLES`` (float32), which are also the FMATCH
        product names. It additionally carries the scan-reference geometry used to build
        footprints (not product columns): each name in ``L1B_SCAN_REFERENCE_VARIABLES``
        and ``Cone_Angle_Rate`` (float64). All these arrays are 1-D and the same length. Under
        ``L1B_GRANULE_TIME_KEY`` it also carries every radiometer time of the granule (datetime64[ns]), the
        dropped footprints' included, which is not aligned with the footprints and is not a product variable.

    Raises
    ------
    ValueError
        If no footprint has finite values for every pass-through / subsatellite
        variable, which would leave nothing to build a product from.
    """
    # Open with default decoding so the CF-encoded time coordinate ("nanoseconds since
    # 1958-01-01") is decoded into datetime64[ns] for us, and _FillValue-tagged fields
    # (the L1B fills are -999 / -9999) are masked to NaN so the finite check below works.
    with smart_open(l1b_file) as handle, xr.open_dataset(handle, engine="h5netcdf") as l1b:
        radiometer_time = l1b[L1B_TIME_VARIABLE].values
        # Read every pass-through variable under its L1B name, which is also its product name.
        passthrough = {name: l1b[name].values for name in L1B_PASSTHROUGH_VARIABLES}
        # Scan-reference geometry (subsatellite point + cone-angle rate), read at
        # float64 for the ray-trace. Not written to the product; feeds footprint build.
        scan_reference = {name: np.asarray(l1b[name].values, dtype=np.float64) for name in L1B_SCAN_REFERENCE_VARIABLES}
        cone_angle_rate = np.asarray(l1b[L1B_CONE_ANGLE_RATE_VARIABLE].values, dtype=np.float64)

    # Keep only footprints where every pass-through variable AND the subsatellite point
    # are finite. Start from an all-True mask and AND in each variable's finite mask, so
    # a NaN in ANY of them drops that footprint. The cone-angle rate is intentionally
    # excluded: an unknown scan rate must not discard an otherwise-good footprint.
    finite = np.ones(radiometer_time.shape, dtype=bool)
    for values in (*passthrough.values(), *scan_reference.values()):
        finite &= np.isfinite(values)

    n_finite = int(finite.sum())
    if n_finite == 0:
        raise ValueError(
            f"No usable footprints in L1B file {AnyPath(l1b_file).name}: every record has a non-finite value in at least one of "
            f"the pass-through or subsatellite variables "
            f"({', '.join(sorted({*L1B_PASSTHROUGH_VARIABLES, *L1B_SCAN_REFERENCE_VARIABLES}))})."
        )
    if n_finite < finite.size:
        logger.info(
            "Dropped %d of %d L1B footprints with non-finite geolocation/viewing angles",
            finite.size - n_finite,
            finite.size,
        )

    granule_time = radiometer_time.astype("datetime64[ns]")
    radiometer_time = radiometer_time[finite]
    passthrough = {name: values[finite] for name, values in passthrough.items()}
    scan_reference = {name: values[finite] for name, values in scan_reference.items()}
    cone_angle_rate = cone_angle_rate[finite]

    # This loader is the input boundary, so it is where the FMATCH dtypes are allocated:
    # cast every pass-through variable to the float32 the definition declares (L1B may store
    # them at wider precision) and the time coordinate to datetime64[ns]. Typing here means
    # everything downstream inherits the right dtypes and conformance passes without an auto-cast.
    result: dict[str, np.ndarray] = {
        FMATCH_RADIOMETER_TIME_COORDINATE: radiometer_time.astype("datetime64[ns]"),
    }
    result.update({name: values.astype(np.float32) for name, values in passthrough.items()})
    result.update(scan_reference)
    result[L1B_CONE_ANGLE_RATE_VARIABLE] = cone_angle_rate
    result[L1B_GRANULE_TIME_KEY] = granule_time
    return result
