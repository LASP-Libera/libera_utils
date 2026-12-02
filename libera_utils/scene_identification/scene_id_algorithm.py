"""SCENE-ID algorithm runners for the Libera radiometer.

This module is the single home for every SCENE-ID runner. The radiometer-timescale
(``SCENE-ID-CAM``, ``SCENE-ID-IMAGER``) and camera-timescale
(``SCENE-ID-CAM-CAMTIME``, ``SCENE-ID-IMAGER-CAMTIME``) products are structurally identical: read an input
manifest, keep the FMATCH input files of a particular product, run scene identification on each footprint, write
the resulting SCENE-ID product, and emit an output manifest. They differ only by a handful of parameters:

* which FMATCH product id counts as an input (``FMATCH-CAM`` vs ``FMATCH-CAM-CAMTIME`` etc.),
* which :class:`~libera_utils.scene_identification.scene_id.FootprintData` factory reads it,
* which product-definition YAML / time variable the output is written against,
* which scene classifications are run, and
* logging labels.

:func:`run_algorithm` is parameterized by a small :class:`SceneIdRunnerConfig`. The concrete runners are just
the four :data:`SceneIdRunnerConfig` values collected in ``RUNNER_CONFIGS``, keyed by the ``ProcessingStepIdentifier``
that writes each product (``aux-scene-id-cam``, ``aux-scene-id-cam-camtime``, ``aux-scene-id-imager``,
``aux-scene-id-imager-camtime``). Every variant runs from the one ``libera-utils scene-id <manifest>`` command, and so
from one container image: the input manifest's ``configuration["processing_step_id"]``, or the
``--processing_step_id`` option, names the step to run, as for FMATCH. A new SCENE-ID variant is one config plus one
registry entry, no new module.
"""

import argparse
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import xarray as xr
from cloudpathlib import AnyPath, S3Path

from libera_utils import Manifest
from libera_utils.config import config
from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.io.filenaming import LiberaDataProductFilename
from libera_utils.io.manifest import resolve_processing_step_id
from libera_utils.io.netcdf import fill_in_dtype, write_libera_data_product
from libera_utils.io.product_definition import ALGORITHM_VERSION_ATTRIBUTE, LiberaDataProductDefinition
from libera_utils.logutil import configure_task_logging
from libera_utils.scene_identification import FootprintData
from libera_utils.scene_identification.scene_definitions import SCENE_ID_INTEGER_FILL_VALUE
from libera_utils.scene_identification.scene_id import (
    CAMERA_TIME_VARIABLE,
    RADIOMETER_TIME_DIMENSION,
    standard_scene_definitions,
)
from libera_utils.version import version

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SceneIdRunnerConfig:
    """Everything that distinguishes one SCENE-ID runner from another.

    Attributes
    ----------
    input_product_id : DataProductIdentifier
        The Libera product id that counts as an input for this runner (e.g. ``aux_fmatch_cam`` or
        ``aux_fmatch_cam_camtime``). Files of any other Libera product are skipped. See :func:`collect_input_files`.
    reader : Callable[[str | Path | S3Path], FootprintData]
        The :class:`~libera_utils.scene_identification.scene_id.FootprintData` factory that reads one input file (e.g. ``FootprintData.from_fmatch_cam`` or
        ``FootprintData.from_fmatch_cam_camtime``).
    product_definition_path : Path
        Path to the SCENE-ID product-definition YAML the output is validated/written against.
    time_variable : str
        Name of the datetime64 coordinate variable in the written product (``RADIOMETER_TIME`` or ``CAMERA_TIME``).
    scene_types : list[str]
        Scene classification types to run (e.g. SCENE-ID-CAM runs ``["erbe", "unfiltering"]``).
    log_prefix : str
        Short label used in task-log filenames (e.g. ``scene_id_cam`` / ``scene_id_cam_camtime``).
    """

    input_product_id: DataProductIdentifier
    reader: Callable[[str | Path | S3Path], FootprintData]
    product_definition_path: Path
    time_variable: str
    scene_types: list[str]
    log_prefix: str


# --- Per-variant runner configs ------------------------------------------------------------------------------------
#
# Each config below is a complete SCENE-ID runner. The comment on each records the domain rationale for its parameter
# choices; the shared engine (run_algorithm and friends) is otherwise identical across every config in RUNNER_CONFIGS.

# SCENE-ID-CAM (radiometer timescale): the lowest-latency (camera / near-real-time) product. Input is FMATCH-CAM
# (one footprint per RADIOMETER_TIME carrying the Libera-camera-derived cloud fraction). Runs ERBE and unfiltering
# (both keyed off Surface_Type and Cloud_Fraction) but not TRMM, whose classification variables are unavailable.
CAM_CONFIG = SceneIdRunnerConfig(
    input_product_id=DataProductIdentifier.aux_fmatch_cam,
    reader=FootprintData.from_fmatch_cam,
    product_definition_path=Path(config.get("SCENE_ID_CAM_PRODUCT_DEFINITION")),
    time_variable=RADIOMETER_TIME_DIMENSION,
    scene_types=["erbe", "unfiltering"],
    log_prefix="scene_id_cam",
)

# SCENE-ID-CAM-CAMTIME (camera timescale): reads FMATCH-CAM-CAMTIME on the 2-D (CAMERA_TIME, PSEUDOFOOTPRINT) grid
# and runs ERBE only; unfiltering runs on the radiometer timescale. It carries FMATCH's footprint identifiers (camera
# pixel-block bounds, PSF bounding box, geolocation) through unchanged.
CAM_CAMTIME_CONFIG = SceneIdRunnerConfig(
    input_product_id=DataProductIdentifier.aux_fmatch_cam_camtime,
    reader=FootprintData.from_fmatch_cam_camtime,
    product_definition_path=Path(config.get("SCENE_ID_CAM_CAMTIME_PRODUCT_DEFINITION")),
    time_variable=CAMERA_TIME_VARIABLE,
    scene_types=["erbe"],
    log_prefix="scene_id_cam_camtime",
)

# SCENE-ID-IMAGER (radiometer timescale): input is FMATCH-IMAGER (one footprint per RADIOMETER_TIME carrying the
# CERES SSF clear coverage for cloud fraction, the CLDPIX cloud optical depth and particle phase for TRMM, the
# ERA5 winds for surface wind, and the IGBP surface type). Because those extra TRMM inputs are present it runs the
# full TRMM classification in addition to ERBE and unfiltering. from_fmatch_imager raises a clear error if handed a
# file lacking the CERES_SSF/CLDPIX variables (e.g. a FMATCH-CAM product).
IMAGER_CONFIG = SceneIdRunnerConfig(
    input_product_id=DataProductIdentifier.aux_fmatch_imager,
    reader=FootprintData.from_fmatch_imager,
    product_definition_path=Path(config.get("SCENE_ID_IMAGER_PRODUCT_DEFINITION")),
    time_variable=RADIOMETER_TIME_DIMENSION,
    scene_types=["erbe", "unfiltering", "trmm"],
    log_prefix="scene_id_imager",
)

# SCENE-ID-IMAGER-CAMTIME (camera timescale): reads FMATCH-IMAGER-CAMTIME on the 2-D (CAMERA_TIME, PSEUDOFOOTPRINT)
# grid and runs ERBE and TRMM; unfiltering runs on the radiometer timescale. Like SCENE-ID-CAM-CAMTIME it carries
# FMATCH's footprint identifiers through unchanged.
IMAGER_CAMTIME_CONFIG = SceneIdRunnerConfig(
    input_product_id=DataProductIdentifier.aux_fmatch_imager_camtime,
    reader=FootprintData.from_fmatch_imager_camtime,
    product_definition_path=Path(config.get("SCENE_ID_IMAGER_CAMTIME_PRODUCT_DEFINITION")),
    time_variable=CAMERA_TIME_VARIABLE,
    scene_types=["erbe", "trmm"],
    log_prefix="scene_id_imager_camtime",
)

# Registry of every SCENE-ID runner, keyed by the processing step that writes its product. The input manifest's
# configuration["processing_step_id"] (or --processing_step_id) selects the entry. Adding a variant is one config plus
# one entry.
RUNNER_CONFIGS: dict[ProcessingStepIdentifier, SceneIdRunnerConfig] = {
    ProcessingStepIdentifier.aux_scene_id_cam: CAM_CONFIG,
    ProcessingStepIdentifier.aux_scene_id_cam_camtime: CAM_CAMTIME_CONFIG,
    ProcessingStepIdentifier.aux_scene_id_imager: IMAGER_CONFIG,
    ProcessingStepIdentifier.aux_scene_id_imager_camtime: IMAGER_CAMTIME_CONFIG,
}


def resolve_runner_config(
    manifest: Manifest, processing_step_id: str | ProcessingStepIdentifier | None = None
) -> SceneIdRunnerConfig:
    """Select the SCENE-ID runner config for the processing step a run is for.

    The step comes from the input manifest's ``configuration["processing_step_id"]``, from ``processing_step_id``
    (the ``--processing_step_id`` command-line option), or from both when they agree; see
    :func:`~libera_utils.io.manifest.resolve_processing_step_id`.

    Parameters
    ----------
    manifest : Manifest
        The run's input manifest.
    processing_step_id : str | ProcessingStepIdentifier, optional
        The processing step given outside the manifest, as a ``ProcessingStepIdentifier`` or its value (e.g.
        ``"aux-scene-id-cam"``).

    Returns
    -------
    SceneIdRunnerConfig
        The ``RUNNER_CONFIGS`` entry for the step.

    Raises
    ------
    ~libera_utils.io.manifest.ProcessingStepIdMismatchError
        If the manifest and ``processing_step_id`` both name a step and the two differ.
    ValueError
        If neither names a step, or the step named is not one of the SCENE-ID processing steps.
    """
    return RUNNER_CONFIGS[resolve_processing_step_id(manifest, processing_step_id, RUNNER_CONFIGS, "SCENE-ID")]


def scene_id_cli_handler(parsed_args: argparse.Namespace) -> Path | S3Path:
    """Run the SCENE-ID variant an input manifest is for.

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
    ~libera_utils.io.manifest.ProcessingStepIdMismatchError
        If the manifest and ``--processing_step_id`` name different processing steps.
    FileNotFoundError
        If an input file or the product definition does not exist.
    ValueError
        If no SCENE-ID processing step is named, if the ``PROCESSING_PATH`` environment variable is not set, if a
        manifest file's name does not parse as a Libera data product filename, if the manifest lists no input of the
        runner's product, or if an input cannot be classified: it lacks a variable the reader reads, no footprint has
        an ``IGBP_Surface_Type``, its cloud-fraction source is all fill or outside [0, 100] percent, its CLDPIX
        phase holds a code other than 1 or 2, or an ``IGBP_Surface_Type`` is not a whole number 1 to 20.
    """
    return run_algorithm(AnyPath(parsed_args.manifest), parsed_args.processing_step_id)


def run_algorithm(
    manifest_path: Path | S3Path, processing_step_id: str | ProcessingStepIdentifier | None = None
) -> Path | S3Path:
    """Run a SCENE-ID processing workflow from an input manifest.

    Parameters
    ----------
    manifest_path : Path | S3Path
        Path to the input manifest file listing the FMATCH input file(s).
    processing_step_id : str | ProcessingStepIdentifier, optional
        The SCENE-ID processing step to run, when the manifest's ``configuration["processing_step_id"]`` does not name
        it; see :func:`resolve_runner_config`.

    Returns
    -------
    Path | S3Path
        Path to the written output manifest file.

    Raises
    ------
    ~libera_utils.io.manifest.ProcessingStepIdMismatchError
        If the manifest and ``processing_step_id`` name different processing steps.
    FileNotFoundError
        If an input file or the product definition does not exist.
    ValueError
        If no SCENE-ID processing step is named, if the ``PROCESSING_PATH`` environment variable is not set, if a
        manifest file's name does not parse as a Libera data product filename, if the manifest lists no input of the
        runner's product, or if an input cannot be classified: it lacks a variable the reader reads, no footprint has
        an ``IGBP_Surface_Type``, its cloud-fraction source is all fill or outside [0, 100] percent, its CLDPIX
        phase holds a code other than 1 or 2, or an ``IGBP_Surface_Type`` is not a whole number 1 to 20.
    """
    # Step 1: Read the input manifest and select the runner it is for.
    input_manifest = Manifest.from_file(AnyPath(manifest_path))
    config = resolve_runner_config(input_manifest, processing_step_id)
    configure_task_logging(f"{config.log_prefix}_{datetime.now(UTC)}")
    logger.info(
        {
            "msg": "Step 1: Read the input manifest",
            "runner": config.log_prefix,
            "manifest": input_manifest.model_dump(mode="json"),
        }
    )

    dropbox_path = os.getenv("PROCESSING_PATH")
    if not dropbox_path:
        raise ValueError("PROCESSING_PATH environment variable is not set")

    # Step 2: Collect the configured Libera FMATCH product file(s) from the manifest.
    input_label = config.input_product_id.value
    logger.info("Step 2: Collecting %s input files from the manifest", input_label)
    input_file_paths = collect_input_files(input_manifest, config.input_product_id)
    if not input_file_paths:
        raise ValueError(
            f"The input manifest lists no {input_label} file, which {config.log_prefix} reads. Add the {input_label} "
            "file(s) of the run to the input manifest's files."
        )

    # Step 3: Run scene identification and write data product.
    logger.info("Step 3: Running scene identification and writing data products")
    output_data_file_paths: list[LiberaDataProductFilename] = []
    for input_file_path in input_file_paths:
        footprint_data = run_scene_identification(input_file_path, config)
        output_file = create_and_write_data_product(
            footprint_data=footprint_data,
            input_file_name=AnyPath(input_file_path).name,
            output_path=dropbox_path,
            config=config,
        )
        output_data_file_paths.append(output_file)

    # Step 4: Create the output manifest from the input manifest.
    logger.info("Step 4: Creating the output manifest")
    output_manifest = Manifest.output_manifest_from_input_manifest(input_manifest)

    # Step 5: Register the written data product file(s) on the output manifest.
    logger.info(
        {
            "msg": "Step 5: Adding data files to the output manifest",
            "files": [str(output_file.path) for output_file in output_data_file_paths],
        }
    )
    output_manifest.add_files(*[output_file.path for output_file in output_data_file_paths])

    # Step 6: Write the output manifest to the dropbox.
    logger.info("Step 6: Writing the output manifest")
    output_manifest_filepath = output_manifest.write(dropbox_path)
    logger.info({"msg": "Output manifest written", "path": str(output_manifest_filepath)})

    return output_manifest_filepath


def collect_input_files(input_manifest: Manifest, input_product_id: DataProductIdentifier) -> list[str]:
    """Select the input files referenced by a manifest for a runner.

    Keeps exactly the manifest files whose Libera product id equals ``input_product_id`` (e.g. ``aux_fmatch_cam`` or
    ``aux_fmatch_cam_camtime``), and skips files of any other Libera product. A file whose name does not parse as a
    ``LiberaDataProductFilename`` raises, so a misnamed input is not dropped from the run unnoticed.

    Parameters
    ----------
    input_manifest : Manifest
        The input manifest to inspect.
    input_product_id : DataProductIdentifier
        The Libera product id to keep (e.g. ``aux_fmatch_cam`` or ``aux_fmatch_cam_camtime``).

    Returns
    -------
    list[str]
        The manifest filenames identified as inputs, in manifest order.

    Raises
    ------
    ValueError
        If a manifest file's name does not parse as a Libera data product filename.
    """
    input_label = input_product_id.value
    input_file_paths: list[str] = []
    for filename in input_manifest.files:
        try:
            libera_filename = LiberaDataProductFilename(filename)
        except ValueError as err:
            raise ValueError(
                f"Input manifest file {filename} does not parse as a Libera data product filename, so SCENE-ID cannot "
                f"tell whether it is the {input_label} input. List each input under its Libera product filename, and "
                "only the files of this run."
            ) from err
        # Parsed as a Libera product; keep it only if it is the configured input product.
        if libera_filename.data_product_id is input_product_id:
            logger.info("Recording %s input file: %s", input_label, filename)
            input_file_paths.append(filename)
        else:
            logger.info(
                "Skipping Libera product '%s' (not %s): %s",
                libera_filename.data_product_id.value,
                input_label,
                filename,
            )
    return input_file_paths


def run_scene_identification(fmatch_file_path: str | Path | S3Path, config: SceneIdRunnerConfig) -> FootprintData:
    """Classify all footprints in a single input file into scene IDs.

    Parameters
    ----------
    fmatch_file_path : str | pathlib.Path | cloudpathlib.S3Path
        Path (local or S3) to an input FMATCH product NetCDF file.
    config : SceneIdRunnerConfig
        Runner parameters supplying the reader and scene types.

    Returns
    -------
    FootprintData
        The processed footprint data, with derived variables and scene IDs added, plus the observation-time variable
        used as the product's time axis.

    Raises
    ------
    FileNotFoundError
        If ``fmatch_file_path`` does not exist.
    ValueError
        If the reader cannot classify the input: it lacks a variable the reader reads, no footprint has an
        ``IGBP_Surface_Type``, its cloud-fraction source is all fill or outside [0, 100] percent, its CLDPIX phase
        holds a code other than 1 or 2, or an ``IGBP_Surface_Type`` is not a whole number 1 to 20.

    Notes
    -----
    The reader (e.g. :meth:`~libera_utils.scene_identification.scene_id.FootprintData.from_fmatch_cam` / :meth:`~libera_utils.scene_identification.scene_id.FootprintData.from_fmatch_cam_camtime`) opens the file
    through :func:`~libera_utils.io.smart_open.smart_open`, so local and S3 inputs are handled uniformly.
    """
    logger.info("Running scene identification on %s", fmatch_file_path)
    footprint_data = config.reader(fmatch_file_path)
    # Run the config's classifications. identify_scenes also records each matched scene's property-bin bounds, which
    # the SCENE-ID product definitions declare.
    footprint_data.identify_scenes(scene_definitions=standard_scene_definitions(config.scene_types))
    return footprint_data


def _fill_missing_integer_values(product_dataset: xr.Dataset, definition: LiberaDataProductDefinition) -> xr.Dataset:
    """Cast float-held integer variables to their declared dtype, writing the declared ``_FillValue`` where NaN.

    Classification carries integer categories such as ``Surface_Type`` as float so a footprint with a missing input
    can hold NaN, and such a footprint is unmatched. Each integer variable that can be missing declares its
    ``_FillValue`` in the SCENE-ID product definition (``SCENE_ID_INTEGER_FILL_VALUE``, -1, as FMATCH declares), and
    takes it where it is NaN; a float variable keeps NaN. Every scene bounds ``Surface_Type``, so a footprint with a
    missing surface type has scene ID 0, which flags the footprint as unmatched.

    Parameters
    ----------
    product_dataset : xarray.Dataset
        The product variables, as built from the footprint data.
    definition : LiberaDataProductDefinition
        The SCENE-ID product definition.

    Returns
    -------
    xarray.Dataset
        ``product_dataset`` with every integer-declared variable in its declared dtype.

    Raises
    ------
    ValueError
        If an integer variable holds NaN and declares no ``_FillValue``, or declares one its dtype cannot hold.
    """
    for name, variable_definition in definition.variables.items():
        dtype = np.dtype(variable_definition.dtype)
        if dtype.kind in "iu" and name in product_dataset and product_dataset[name].dtype.kind == "f":
            values = product_dataset[name]
            if not values.isnull().any():
                product_dataset[name] = values.astype(dtype)
                continue
            fill_value = variable_definition.attributes.get("_FillValue")
            if fill_value is None:
                raise ValueError(
                    f"{name} has missing values but declares no _FillValue. Declare _FillValue: "
                    f"{SCENE_ID_INTEGER_FILL_VALUE} on {name} in the SCENE-ID product definition."
                )
            if fill_in_dtype(fill_value, dtype) is None:
                raise ValueError(
                    f"{name} declares _FillValue {fill_value}, which its dtype {dtype} cannot hold. Declare {name} "
                    "with a signed integer dtype in the SCENE-ID product definition."
                )
            product_dataset[name] = values.fillna(fill_value).astype(dtype)
    return product_dataset


def create_and_write_data_product(
    footprint_data: FootprintData,
    input_file_name: str,
    output_path: str | Path | S3Path,
    config: SceneIdRunnerConfig,
) -> LiberaDataProductFilename:
    """Write a footprint dataset as a SCENE-ID Libera NetCDF data product.

    Parameters
    ----------
    footprint_data : FootprintData
        Processed footprint data containing scene IDs.
    input_file_name : str
        Name of the input file, recorded on the product as provenance (``InputGranules`` attribute).
    output_path : str | pathlib.Path | cloudpathlib.S3Path
        Directory / prefix in the processing dropbox where the product file is written.
    config : SceneIdRunnerConfig
        Runner parameters supplying the product definition path and time variable.

    Returns
    -------
    LiberaDataProductFilename
        The written data product file, with a proper Libera filename.

    Raises
    ------
    FileNotFoundError
        If the SCENE-ID product definition cannot be found in the installed libera_utils package.
    """
    if not config.product_definition_path.exists():
        raise FileNotFoundError(f"SCENE-ID product definition not found: {config.product_definition_path}")

    # Finalize onto the product's time axis (promote the time variable to a coordinate; the data already lives on the
    # correct dimension) so the product aligns 1:1 with its upstream product.
    product_dataset = footprint_data.to_time_product(config.time_variable)

    # Keep only the variables/coordinates declared in the product definition. FootprintData carries intermediate
    # inputs (e.g. clear_area, surface_wind_u/v) that the classification consumes but that are
    # not part of the SCENE-ID product; dropping them here keeps the written product to exactly its definition
    # rather than leaking undeclared variables (the conformance check does not flag extras).
    definition = LiberaDataProductDefinition.from_yaml(config.product_definition_path)
    declared = set(definition.coordinates) | set(definition.variables)
    keep = [name for name in product_dataset.variables if name in declared]
    product_dataset = _fill_missing_integer_values(product_dataset[keep], definition)

    # Materialize any declared coordinate not yet present in .coords so the written product passes the coordinate
    # conformance check.
    for name, coord_def in definition.coordinates.items():
        if name in product_dataset.coords:
            continue
        if name in product_dataset.variables:
            product_dataset = product_dataset.set_coords(name)
        elif name in product_dataset.dims:
            index = np.arange(product_dataset.sizes[name], dtype=coord_def.dtype)
            product_dataset = product_dataset.assign_coords({name: (name, index)})

    product_dataset.attrs["InputGranules"] = input_file_name
    product_dataset.attrs[ALGORITHM_VERSION_ATTRIBUTE] = version()

    output_file_path = write_libera_data_product(
        data_product_definition=config.product_definition_path,
        data=product_dataset,
        output_path=output_path,
        time_variable=config.time_variable,
        strict=True,
    )
    logger.info(
        {
            "msg": "Wrote data product",
            "product": output_file_path.data_product_id.value,
            "path": str(output_file_path.path),
        }
    )
    return output_file_path
