"""Plugin module for mocking S3 buckets"""

import os
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import netCDF4
import numpy as np
import pytest
from cloudpathlib import S3Path

from libera_utils.constants import DataProductIdentifier, ManifestType, ProcessingStepIdentifier
from libera_utils.footprint_matching.footprint_match_algorithm import (
    RUNNER_CONFIGS,
)
from libera_utils.footprint_matching.readers.registry import ReaderRegistry
from libera_utils.footprint_matching.types import OperationalMode
from libera_utils.io.filenaming import AbstractValidFilename, LiberaDataProductFilename
from libera_utils.io.manifest import PROCESSING_STEP_ID_CONFIGURATION_KEY, Manifest
from libera_utils.io.smart_open import smart_copy_file
from tests.plugins.data_path_fixtures import FMATCH_REAL_ZIP_NAMES
from tests.plugins.footprint_matching_fixtures import L1B_DAY


def libera_product_filename(product_id: DataProductIdentifier) -> str:
    """A valid Libera data product filename for ``product_id``, covering the synthetic L1B input's day.

    A plain function rather than a fixture, so a test module can build its ``pytest.mark.parametrize`` cases with it.
    """
    day = L1B_DAY.astype(datetime)
    return LiberaDataProductFilename.from_filename_parts(
        product_name=product_id,
        version="V1-0-0",
        utc_start=datetime(day.year, day.month, day.day, tzinfo=UTC),
        utc_end=datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=UTC),
    ).path.name


# The name a granule of each FMATCH reader's product is staged under for a run: a name in the product's ingested form,
# which the runner selects the granule by. The test data's upstream names carry a "_subset" suffix and its ERA5 files are
# not in the SDC's ERA5 form, so neither parses. CLDPIX is named for L1B_DAY, onto which it is dated, and IGBP is staged
# as the test data's IGBP zip, which holds the tile under FMATCH_STAGED_IGBP_TILE_NAME.
FMATCH_STAGED_GRANULE_NAMES: dict[DataProductIdentifier, str] = {
    DataProductIdentifier.anc_ceres_noaa20_cldpix: "CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.2026061115.nc",
    DataProductIdentifier.anc_era5_pressure_level: (
        "ECMWF_ERA5-PRESSURE-LEVEL_ERA5_20260611T000000_20260611T010000_R20260812T161100000000.nc"
    ),
    DataProductIdentifier.anc_era5_single_level: (
        "ECMWF_ERA5-SINGLE-LEVEL_ERA5_20260611T000000_20260611T010000_R20260812T161100000000.nc"
    ),
    DataProductIdentifier.anc_ceres_noaa20_ssf: "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.2026061100.nc",
    DataProductIdentifier.anc_modis_igbp: FMATCH_REAL_ZIP_NAMES[DataProductIdentifier.anc_modis_igbp],
    DataProductIdentifier.anc_nsidc_ice_snow: "NISE_AMSR2_20260611.HDFEOS",
    DataProductIdentifier.anc_viirs_noaa20_aod: "AERDB_D3_VIIRS_NOAA20.A2026162.021.2026166001045.nc",
}
FMATCH_STAGED_IGBP_TILE_NAME = "MCD12Q1.A2025001.h21v07.061.2026293135651.hdf"


@pytest.fixture
def stage_fmatch_ancillary_granules(
    tmp_path_factory, fmatch_real_ancillary_granules, fmatch_real_ancillary_zips, cldpix_on_day_file_factory
):
    """Factory staging the ancillary granule of every reader active for an FMATCH mode, named as the runner selects it.

    The returned function takes the directory to stage in (local or S3), the mode, and a keyword-only ``empty``. For
    the product of each active reader it writes one granule, the reader's real sample or an empty file when ``empty``
    is true, under the product's name in ``FMATCH_STAGED_GRANULE_NAMES``. IGBP's real granule is the test data's IGBP
    zip, and its empty one a zip holding an empty tile. The real CLDPIX sample is dated onto ``L1B_DAY`` with
    ``cldpix_on_day_file_factory``. Every real granule then covers the synthetic L1B input's day, so a run on it passes
    the granule date check. It returns the staged path by product.
    """

    def _stage(
        directory: Path | S3Path, mode: OperationalMode, *, empty: bool = False
    ) -> dict[DataProductIdentifier, Path | S3Path]:
        build_dir = tmp_path_factory.mktemp("staged_granules")
        if isinstance(directory, Path):
            directory.mkdir(parents=True, exist_ok=True)
        staged: dict[DataProductIdentifier, Path | S3Path] = {}
        for reader_key in sorted(ReaderRegistry.get_readers_for_mode(mode)):
            product_id = ReaderRegistry.get(reader_key).PRODUCT_ID
            if product_id in staged:
                continue
            source = None if empty else fmatch_real_ancillary_granules[reader_key]
            built = build_dir / FMATCH_STAGED_GRANULE_NAMES[product_id]
            if product_id is DataProductIdentifier.anc_modis_igbp and source is None:
                with zipfile.ZipFile(built, "w") as archive:
                    archive.writestr(FMATCH_STAGED_IGBP_TILE_NAME, b"")
            elif source is None:
                built.touch()
            elif product_id is DataProductIdentifier.anc_modis_igbp:
                built.write_bytes(fmatch_real_ancillary_zips[product_id].read_bytes())
            elif product_id is DataProductIdentifier.anc_ceres_noaa20_cldpix:
                cldpix_on_day_file_factory(source, built, L1B_DAY)
            else:
                built.write_bytes(source.read_bytes())
            staged[product_id] = smart_copy_file(built, directory / built.name)
        return staged

    return _stage


@pytest.fixture
def generate_input_manifest_local(tmp_path, test_data_path):
    """Generating test manifest from the data in test_data

    The returned function takes the files to list, relative to ``test_data`` or absolute, and an optional keyword-only
    ``configuration`` dict for the manifest. It writes the manifest under ``tmp_path / "processing"``, so it can be
    called once per test.
    """

    def _generate_input_manifest_local_with_files(*filenames, configuration=None):
        files = []
        for filename in filenames:
            files.append(test_data_path / filename)

        input_manifest = Manifest(manifest_type=ManifestType.INPUT, files=[], configuration=configuration or {})
        input_manifest.add_files(*files)

        os.mkdir(tmp_path / "processing")
        input_manifest_file_path = input_manifest.write(out_path=tmp_path / "processing")

        return input_manifest_file_path

    return _generate_input_manifest_local_with_files


@pytest.fixture
def generate_input_manifest_s3(test_data_path, create_mock_bucket, write_file_to_s3):
    """Generating test manifest from the data in test_data

    The returned function takes the files to upload and list, relative to ``test_data``, and an optional keyword-only
    ``configuration`` dict for the manifest.
    """

    def _generate_input_manifest_s3_with_files(*filenames, configuration=None):
        r_bucket = create_mock_bucket()

        input_manifest = Manifest(manifest_type=ManifestType.INPUT, files=[], configuration=configuration or {})

        for filename in filenames:
            s3_file_path = f"s3://{r_bucket.name}/{filename}"
            local_path = test_data_path / filename
            write_file_to_s3(local_path, s3_file_path)
            input_manifest.add_files(s3_file_path)

        d_bucket = create_mock_bucket()
        input_manifest_file_path = input_manifest.write(out_path=f"s3://{d_bucket.name}/processing")

        return input_manifest_file_path

    return _generate_input_manifest_s3_with_files


@pytest.fixture
def fmatch_input_manifest(stage_fmatch_ancillary_granules):
    """Factory writing an FMATCH input manifest as a processing step hands it to the container.

    The returned function takes the processing step, the input products and the directory (local or S3) of the run's
    inputs. It copies the input products into that directory, stages there the real ancillary granule of every reader
    active for the step's mode with ``stage_fmatch_ancillary_granules``, lists them all in ``files`` and names the step
    in ``configuration["processing_step_id"]``. It returns the written manifest's path.
    """

    def _write(
        processing_step_id: ProcessingStepIdentifier, *input_products: Path, input_dir: Path | S3Path
    ) -> Path | S3Path:
        granules = stage_fmatch_ancillary_granules(input_dir, RUNNER_CONFIGS[processing_step_id].mode)
        manifest = Manifest(
            manifest_type=ManifestType.INPUT,
            configuration={PROCESSING_STEP_ID_CONFIGURATION_KEY: str(processing_step_id)},
        )
        manifest.add_files(*(smart_copy_file(path, input_dir / path.name) for path in input_products))
        manifest.add_files(*granules.values())
        return manifest.write(input_dir)

    return _write


# The external (non-Libera) input products each FMATCH processing step declares in libera_cdk's
# processing_system_dag.json, the graph of processing steps and their input products that the SDC's Manifest Creator
# selects a step's inputs from. A copy for the tests: libera_utils cannot read the original.
FMATCH_DAG_EXTERNAL_INPUTS: dict[ProcessingStepIdentifier, tuple[DataProductIdentifier, ...]] = {
    ProcessingStepIdentifier.aux_fmatch_cam: (DataProductIdentifier.anc_modis_igbp,),
    ProcessingStepIdentifier.aux_fmatch_cam_camtime: (DataProductIdentifier.anc_modis_igbp,),
    ProcessingStepIdentifier.aux_fmatch_imager: (
        DataProductIdentifier.anc_nsidc_ice_snow,
        DataProductIdentifier.anc_modis_igbp,
        DataProductIdentifier.anc_era5_single_level,
        DataProductIdentifier.anc_era5_pressure_level,
        DataProductIdentifier.anc_viirs_noaa20_aod,
        DataProductIdentifier.anc_ceres_noaa20_ssf,
        DataProductIdentifier.anc_ceres_noaa20_cldpix,
    ),
}


def _set_coverage_hour(dataset: netCDF4.Dataset, day: np.datetime64, hour: int) -> int:
    """Move a granule's ``time_coverage_start`` and ``time_coverage_end`` onto ``hour`` of ``day``, keeping the minutes
    and seconds each has, and return the UTC hour ``time_coverage_start`` had before the move."""
    source_hour = int(dataset.getncattr("time_coverage_start").split("T", 1)[1].split(":", 1)[0])
    for name in ("time_coverage_start", "time_coverage_end"):
        _, minutes_on = dataset.getncattr(name).split("T", 1)[1].split(":", 1)
        dataset.setncattr(name, f"{day}T{hour:02d}:{minutes_on}")
    return source_hour


def _ceres_ssf_on_hour(source: Path, directory: Path, hour: int) -> Path:
    """Copy the real CERES SSF granule of ``L1B_DAY`` as the granule of an hour of ``L1B_DAY``.

    The ``time_coverage_*`` attributes, which date the granule, and every footprint's ``Time_and_Position/time``, in
    days since 1970-01-01, move by the same whole hours. The copy is named for the hour.
    """
    compact = str(L1B_DAY).replace("-", "")
    copy = directory / f"CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.{compact}{hour:02d}.nc"
    shutil.copyfile(source, copy)
    with netCDF4.Dataset(copy, "r+") as dataset:
        source_hour = _set_coverage_hour(dataset, L1B_DAY, hour)
        time = dataset["Time_and_Position/time"]
        time[:] = time[:] + (hour - source_hour) / 24
    return copy


def _cldpix_on_hour(source: Path, directory: Path, hour: int, cldpix_on_day_file_factory) -> Path:
    """Copy the real CLDPIX granule, of another day, as the granule of an hour of ``L1B_DAY``.

    ``cldpix_on_day_file_factory`` dates the copy onto ``L1B_DAY``. The ``time_coverage_*`` attributes and every
    ``Observation_Time``, a fractional hour of the day, then move by the same whole hours. A time that leaves the day
    wraps round to stay in the variable's valid range, and the reader dates it to the day nearest the granule's start.
    The copy is named for the hour.
    """
    compact = str(L1B_DAY).replace("-", "")
    copy = cldpix_on_day_file_factory(
        source, directory / f"CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.{compact}{hour:02d}.nc", L1B_DAY
    )
    with netCDF4.Dataset(copy, "r+") as dataset:
        source_hour = _set_coverage_hour(dataset, L1B_DAY, hour)
        observation_time = dataset["Observation_Time"]
        observation_time.set_auto_mask(False)
        hours = observation_time[:]
        is_time = hours != observation_time.getncattr("_FillValue")
        shifted = np.mod(hours[is_time] + (hour - source_hour), 24)
        hours[is_time] = np.minimum(shifted, observation_time.getncattr("valid_range")[1])
        observation_time[:] = hours
    return copy


@pytest.fixture
def fmatch_archived_day_manifest(
    tmp_path_factory, fmatch_real_ancillary_granules, fmatch_real_ancillary_zips, cldpix_on_day_file_factory
):
    """Factory writing an FMATCH input manifest as the SDC's Manifest Creator writes it for ``L1B_DAY``.

    The returned function takes the processing step, the step's Libera input files and, keyword-only, the archive root
    (local or S3). It archives each file at its ``generate_prefixed_path`` under the root, as the SDC archives it, and
    lists them all:

    - the Libera inputs;
    - each external product the step declares in ``FMATCH_DAG_EXTERNAL_INPUTS``: the one file of ``L1B_DAY`` for VIIRS
      AOD and NISE, the one-hour 00:00 sample for each ERA5 product (the archive holds a day file of 24 steps), the
      test data's zip for MODIS-IGBP, and one file for each of the day's 24 hours for an hourly product (CERES SSF,
      CLDPIX), each a copy of the real granule moved onto its hour.

    A product in the keyword-only ``omit`` is left out, as for a manifest missing it. The manifest names the step in
    its configuration and has the desired time range of ``L1B_DAY``, and is written under the root. The function
    returns the manifest's path and the archived names listed for each external product.
    """

    def _write(
        processing_step_id: ProcessingStepIdentifier,
        *libera_inputs: Path,
        archive_root: Path | S3Path,
        omit: tuple[DataProductIdentifier, ...] = (),
    ) -> tuple[Path | S3Path, dict[DataProductIdentifier, list[str]]]:
        build_dir = tmp_path_factory.mktemp("archived_day_granules")
        real = {
            ReaderRegistry.get(reader_key).PRODUCT_ID: path
            for reader_key, path in fmatch_real_ancillary_granules.items()
        }
        built: dict[DataProductIdentifier, list[Path]] = {}
        for product_id in FMATCH_DAG_EXTERNAL_INPUTS[processing_step_id]:
            if product_id in omit:
                continue
            if product_id is DataProductIdentifier.anc_ceres_noaa20_ssf:
                built[product_id] = [_ceres_ssf_on_hour(real[product_id], build_dir, hour) for hour in range(24)]
            elif product_id is DataProductIdentifier.anc_ceres_noaa20_cldpix:
                built[product_id] = [
                    _cldpix_on_hour(real[product_id], build_dir, hour, cldpix_on_day_file_factory) for hour in range(24)
                ]
            else:
                source = (
                    fmatch_real_ancillary_zips[product_id]
                    if product_id is DataProductIdentifier.anc_modis_igbp
                    else real[product_id]
                )
                built[product_id] = [shutil.copyfile(source, build_dir / FMATCH_STAGED_GRANULE_NAMES[product_id])]

        def _archive(path: Path) -> Path | S3Path:
            destination = AbstractValidFilename.from_file_path(path).generate_prefixed_path(archive_root)
            if isinstance(destination, Path):
                destination.parent.mkdir(parents=True, exist_ok=True)
            return smart_copy_file(path, destination)

        manifest = Manifest(
            manifest_type=ManifestType.INPUT,
            configuration={PROCESSING_STEP_ID_CONFIGURATION_KEY: str(processing_step_id)},
        )
        day = L1B_DAY.astype(datetime)
        manifest.add_desired_time_range(
            datetime(day.year, day.month, day.day, tzinfo=UTC),
            datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=UTC),
        )
        manifest.add_files(*(_archive(path) for path in libera_inputs))
        for files in built.values():
            manifest.add_files(*(_archive(path) for path in files))
        listed = {product_id: [path.name for path in files] for product_id, files in built.items()}
        return manifest.write(archive_root), listed

    return _write
