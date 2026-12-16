"""The L1A algorithm: decode one UTC day of an APID's L0 files into its L1A product, from a manifest.

The SDC runs this as the algorithm of every ``l1a-*`` processing step (:data:`L1A_PROCESSING_STEPS`), all from the
``libera-utils-l1a`` image (``libera-utils l1a <manifest>``) on one shared state machine. The input manifest lists
the L0 files of the processing step's APID that reach the day or its buffers, and its configuration carries:

``processing_step_id``
    The ``l1a-*`` processing step the run is for, which names the APID; required (or ``--processing_step_id``).
``start_time``
    The applicable day, as :meth:`~libera_utils.io.manifest.Manifest.add_desired_time_range` writes it
    (:data:`~libera_utils.io.manifest.MANIFEST_TIME_FORMAT`, UTC); its date is the day. Required.

The run does the parse, trim, check and measure of the daily L1A assembly in the L1A user guide. It applies no
completeness check: whatever writes the manifest decides whether the day's L0 is complete, and the run writes the
product from the files the manifest lists. It parses the files, as ground-test captures when they are named
``LIBERA_SDC_<apid>_ccsds_...`` and as flight L0 PDS files otherwise, trims the dataset to the buffered day window,
checks its data times, logs each data-time axis's coverage of the day and writes the APID's L1A product into
``PROCESSING_PATH``. On ``l1a-nom-hk`` it also writes the day's TRIMMED NOM-HK products
(:func:`~libera_utils.l1a.nom_hk_trim.write_trimmed_nom_hk_products`). The output manifest lists every file written.
"""

import argparse
import logging
import os
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import xarray as xr
from cloudpathlib import AnyPath, S3Path

from libera_utils.constants import DataLevel, DataProductIdentifier, LiberaApid, ProcessingStepIdentifier
from libera_utils.io.filenaming import (
    LIBERA_GROUND_CCSDS_REGEX,
    L0Filename,
    LiberaDataProductFilename,
    LiberaGroundCcsdsFilename,
)
from libera_utils.io.manifest import MANIFEST_TIME_FORMAT, Manifest, resolve_processing_step_id
from libera_utils.io.netcdf import write_libera_data_product
from libera_utils.io.product_definition import ALGORITHM_VERSION_ATTRIBUTE, time_variable_range
from libera_utils.l1a.day_coverage import measure_time_axis_coverage
from libera_utils.l1a.day_window import check_data_times, day_bounds, trim_l1a_to_day_window
from libera_utils.l1a.l1a_packet_configs import get_l1a_product_definition_path, get_packet_config
from libera_utils.l1a.nom_hk_trim import TrimmedRunTooLongError, write_trimmed_nom_hk_products
from libera_utils.l1a.packet_slicing import data_time_axes
from libera_utils.l1a.packets import parse_packets_to_l1a_dataset
from libera_utils.l1a.wfov_image_metadata import CAMERA_TIME_COORD
from libera_utils.logutil import configure_task_logging

logger = logging.getLogger(__name__)

#: The processing steps this algorithm runs for, which are the ones whose product is an L1A product.
L1A_PROCESSING_STEPS: tuple[ProcessingStepIdentifier, ...] = tuple(
    step for step in ProcessingStepIdentifier if step.level is DataLevel.L1A
)

_START_TIME_KEY = "start_time"


def l1a_cli_handler(parsed_args: argparse.Namespace) -> Path | S3Path:
    """Run the L1A algorithm on an input manifest.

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
        As :func:`run_algorithm` raises it.
    ~libera_utils.l1a.nom_hk_trim.TrimmedRunTooLongError
        As :func:`run_algorithm` raises it.
    ValueError
        As :func:`run_algorithm` raises it.
    """
    return run_algorithm(AnyPath(parsed_args.manifest), parsed_args.processing_step_id)


def run_algorithm(
    manifest_path: Path | S3Path, processing_step_id: str | ProcessingStepIdentifier | None = None
) -> Path | S3Path:
    """Decode the manifest's L0 files into the applicable day's L1A product and write the output manifest.

    The manifest's configuration is described in this module's docstring. The product, any TRIMMED NOM-HK products
    and the output manifest are written into ``PROCESSING_PATH``.

    Parameters
    ----------
    manifest_path : pathlib.Path | cloudpathlib.S3Path
        Path to the input manifest file.
    processing_step_id : str | ProcessingStepIdentifier, optional
        The L1A processing step to run, when the manifest's ``configuration["processing_step_id"]`` does not name it;
        when both are given they must match.

    Returns
    -------
    pathlib.Path | cloudpathlib.S3Path
        Path to the written output manifest file.

    Raises
    ------
    ~libera_utils.io.manifest.ProcessingStepIdMismatchError
        If the manifest and ``processing_step_id`` name different processing steps.
    ~libera_utils.l1a.nom_hk_trim.TrimmedRunTooLongError
        On ``l1a-nom-hk``, if a calibration run starting on the day lasts past the day window. The day's product and
        its other TRIMMED products are written, and listed in the output manifest, before it is raised.
    ValueError
        If no processing step is named or the one named is not an L1A processing step; if ``PROCESSING_PATH`` is not
        set; if ``start_time`` is missing or malformed; if the manifest lists no file, a file that is not an L0 file
        of the processing step's APID (a construction record included), or both ground-test captures and flight
        files; if no time on the product's time axis falls on the day, or its times would name the product for
        another day; or as packet parsing and product writing raise it.
    """
    input_manifest = Manifest.from_file(AnyPath(manifest_path))
    step = resolve_processing_step_id(input_manifest, processing_step_id, L1A_PROCESSING_STEPS, "L1A")
    configure_task_logging(f"l1a_algorithm_{step}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}")
    product_id = step.products[0]
    apid = product_id.associated_apid

    dropbox_path = os.getenv("PROCESSING_PATH")
    if not dropbox_path:
        raise ValueError(
            "The PROCESSING_PATH environment variable is not set. Set it to the directory or S3 prefix the products "
            "and the output manifest are written to."
        )

    configuration = input_manifest.configuration
    start_time = configuration.get(_START_TIME_KEY)
    try:
        day = datetime.strptime(start_time, MANIFEST_TIME_FORMAT).date()
    except (TypeError, ValueError) as err:
        raise ValueError(
            f'The input manifest\'s configuration["{_START_TIME_KEY}"] is {start_time!r}, which is not a time in the '
            f"form {MANIFEST_TIME_FORMAT}. Set it to the start of the applicable day, as "
            "Manifest.add_desired_time_range writes it."
        ) from err
    files = list(input_manifest.files)
    if not files:
        raise ValueError(
            f"The input manifest lists no file. List the L0 files of APID {int(apid)} ({apid.name}) that reach {day} "
            "or its buffers."
        )
    ground_data = _classify_l0_files(files, apid)
    logger.info(
        {
            "msg": "L1A algorithm input",
            "processing_step_id": str(step),
            "apid": int(apid),
            "applicable_date": day.isoformat(),
            "n_files": len(files),
            "ground_data": ground_data,
        }
    )

    dataset = parse_packets_to_l1a_dataset(files, apid, ground_data=ground_data)
    dataset = trim_l1a_to_day_window(dataset, day=day)
    check_data_times(dataset)
    time_variable = _product_time_variable(apid)
    _require_time_on_day(dataset, time_variable, product_id, day)
    for axis in data_time_axes(dataset):
        coverage = measure_time_axis_coverage(dataset[axis].values, day=day)
        logger.info(
            {
                "msg": "L1A granule coverage",
                "apid": int(apid),
                "applicable_date": day.isoformat(),
                "axis": axis,
                "day_frac": coverage.day_frac,
                "left_frac": coverage.left_frac,
                "right_frac": coverage.right_frac,
                "max_gap_s": coverage.max_gap.total_seconds(),
                "n_times": coverage.n_times,
            }
        )

    written = write_libera_data_product(
        get_l1a_product_definition_path(apid), dataset, dropbox_path, time_variable=time_variable
    )
    logger.info({"msg": "Wrote L1A product", "path": str(written.path), "time_variable": time_variable})
    written_paths = [written.path]

    too_long = None
    if step is ProcessingStepIdentifier.l1a_nom_hk:
        try:
            trimmed = write_trimmed_nom_hk_products(dataset, dropbox_path, source_product_filename=written.path)
        except TrimmedRunTooLongError as err:
            # The day's other runs were written before the error; they are listed in the output manifest.
            trimmed, too_long = err.written, err
        written_paths.extend(trimmed_filename.path for trimmed_filename in trimmed)
        logger.info({"msg": "Wrote TRIMMED NOM-HK products", "paths": [str(t.path) for t in trimmed]})

    output_manifest = Manifest.output_manifest_from_input_manifest(input_manifest)
    output_manifest.add_files(*written_paths)
    output_manifest_path = output_manifest.write(dropbox_path)
    logger.info({"msg": "Output manifest written", "path": str(output_manifest_path)})
    if too_long is not None:
        raise too_long
    return output_manifest_path


def _classify_l0_files(paths: list[str], apid: LiberaApid) -> bool:
    """Check that every file is an L0 file of the APID, and return whether they are ground-test captures.

    Parameters
    ----------
    paths : list[str]
        The input manifest's files.
    apid : LiberaApid
        The processing step's APID.

    Returns
    -------
    bool
        True when every file is a ground-test capture, False when every file is a flight L0 PDS file.

    Raises
    ------
    ValueError
        If a file's name is not an L0 PDS or ground-test capture name, the file is not of the APID's L0 product (a
        construction record included), or the files mix ground-test captures and flight files.
    """
    expected = apid.data_product_id
    kinds: dict[bool, str] = {}
    for path in paths:
        name = AnyPath(path).name
        filename: L0Filename | LiberaGroundCcsdsFilename
        try:
            filename = L0Filename(path)
        except ValueError:
            try:
                filename = LiberaGroundCcsdsFilename(path)
            except ValueError as err:
                # The pattern only chooses the message: a name in the capture form has a field to correct.
                if LIBERA_GROUND_CCSDS_REGEX.match(name):
                    raise ValueError(
                        f"Input manifest file {name} is not named as an L0 PDS file or a ground-test capture: {err} "
                        f"List only L0 files of APID {int(apid)} ({apid.name})."
                    ) from err
                raise ValueError(
                    f"Input manifest file {name} is not named as an L0 PDS file or a ground-test capture; see File "
                    f"Naming in the libera_utils documentation for both forms. List only L0 files of APID {int(apid)} "
                    f"({apid.name})."
                ) from None
        if filename.data_product_id != expected:
            raise ValueError(
                f"Input manifest file {name} is a file of {filename.data_product_id}, not {expected}. List only L0 "
                f"files of APID {int(apid)} ({apid.name})."
            )
        kinds.setdefault(isinstance(filename, LiberaGroundCcsdsFilename), name)
    if len(kinds) > 1:
        raise ValueError(
            f"The input manifest lists both ground-test captures (e.g. {kinds[True]}) and flight L0 PDS files (e.g. "
            f"{kinds[False]}). A day is assembled from one or the other; list only one kind."
        )
    return True in kinds


def _product_time_variable(apid: LiberaApid) -> str:
    """Return the time variable that names the APID's L1A product, the one the L1A Preprocessor names it from.

    ``CAMERA_TIME`` for WFOV SCI; else the first sample group's time dimension for an APID with sample groups; else
    the packet time coordinate.

    Parameters
    ----------
    apid : LiberaApid
        The product's APID.

    Returns
    -------
    str
        The time variable's name.
    """
    packet_config = get_packet_config(apid)
    if apid == LiberaApid.icie_wfov_sci:
        return CAMERA_TIME_COORD
    if packet_config.sample_groups:
        return packet_config.sample_groups[0].sample_time_dimension
    return packet_config.packet_time_coordinate


def _require_time_on_day(dataset: xr.Dataset, time_variable: str, product_id: DataProductIdentifier, day: date) -> None:
    """Raise unless the product's time axis has a time on the day and its file would be named for the day.

    A product with times only in a buffer, or whose first and last times have their midpoint on the adjacent day,
    would be named, and archived, under that adjacent day.

    Parameters
    ----------
    dataset : xarray.Dataset
        The trimmed L1A dataset.
    time_variable : str
        The product's time variable.
    product_id : DataProductIdentifier
        The product the dataset is written as.
    day : datetime.date
        The applicable day.

    Raises
    ------
    ValueError
        If no time on ``time_variable`` is in ``[day, day + 1)``, or the applicable date of the product's filename
        (:attr:`~libera_utils.io.filenaming.LiberaDataProductFilename.applicable_date`) is not ``day``.
    """
    apid = product_id.associated_apid
    bounds = day_bounds(day)
    # The data axes are datetime64, which carries no timezone; the bounds are UTC by construction.
    day_start = np.datetime64(bounds.day_start.replace(tzinfo=None), "us")
    day_end = np.datetime64(bounds.day_end.replace(tzinfo=None), "us")
    times = dataset[time_variable].values
    on_day = int(np.count_nonzero((times >= day_start) & (times < day_end)))
    if on_day == 0:
        found = "none in its window" if times.size == 0 else f"{times.size}, all in its buffers"
        raise ValueError(
            f"APID {int(apid)} ({apid.name}) has no {time_variable} time on {day} ({found}), so no product is written. "
            "Check that the manifest lists the L0 files of this day."
        )
    first, last = time_variable_range(dataset, time_variable)
    named_for = LiberaDataProductFilename.from_filename_parts(
        product_name=product_id,
        version=dataset.attrs[ALGORITHM_VERSION_ATTRIBUTE],
        utc_start=first,
        utc_end=last,
    ).applicable_date
    if named_for != day:
        raise ValueError(
            f"APID {int(apid)} ({apid.name}) {time_variable} times in the window of {day} run from "
            f"{first.isoformat()} to {last.isoformat()}, so the product would be named for {named_for}, not {day}, and "
            f"no product is written. List the rest of {day}'s L0 files in the manifest, or leave {day} without a "
            "product when it has no more data."
        )
