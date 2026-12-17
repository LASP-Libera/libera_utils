"""Integration tests for the FMATCH runners: one full run per variant, as the ``libera-utils-fmatch`` container runs it.

Each test gives the run only what a processing step gives the container: the ``PROCESSING_PATH`` environment variable
and an input manifest, passed to the ``libera-utils fmatch <manifest>`` entrypoint. The manifest names the processing
step in its configuration and lists the input products and the shortened real ancillary granules from
``tests/test_data/footprint_matching``, each under a name in its product's ingested form, which the runner selects it
by, so every reader opens a file in its distributed format. The granules cover the synthetic L1B input's day,
2026-06-11, so they pass the runner's granule date check; CLDPIX, of which no granule of that day is available, is dated
onto it by ``stage_fmatch_ancillary_granules``. Nothing in the runner is patched. The manifest, every input and the
dropbox are on local disk or in mocked S3; the runner copies S3 ancillary granules to local disk for the readers.

The archived-day tests instead give the run a manifest as the SDC's Manifest Creator, the service that writes a
production run's input manifest, writes it for one day. It lists every external (non-Libera) product the SDC's
processing graph declares for the step: the day's one file of each daily product, the MODIS-IGBP zip, and a file for
each of the day's 24 hours of each hourly product. The files are at the archive's prefixed paths
(``generate_prefixed_path``) on local disk or in mocked S3.

The day-window tests give the run the manifest libera_cdk's FMATCH Manifest Creator writes: each daily and hourly
external product for the day before, the day of and the day after the L1B's day (NISE for the day and the two days
after), with the real granules moved onto each day.

The shortened granules cover small regions away from the synthetic footprints, so most of a product's external
columns are fill. These tests check that a run gets from manifest to product, not the aggregated values, which the
product tests check.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from cloudpathlib import S3Path

from libera_utils import cli
from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.footprint_matching.footprint_match_algorithm import (
    L1B_TIME_VARIABLE,
    RUNNER_CONFIGS,
)
from libera_utils.footprint_matching.product import L1B_PASSTHROUGH_VARIABLES, FmatchInputError
from libera_utils.footprint_matching.readers.registry import ReaderRegistry
from libera_utils.footprint_matching.types import FmatchCoverageFlag
from libera_utils.io.filenaming import MANIFEST_FILE_REGEX, LiberaDataProductFilename
from libera_utils.io.manifest import Manifest, ManifestType
from libera_utils.io.smart_open import smart_copy_file
from libera_utils.version import version
from tests.plugins.manifest_fixtures import (
    FMATCH_DAG_EXTERNAL_INPUTS,
    FMATCH_STAGED_GRANULE_NAMES,
    aod_on_day,
    nise_on_day,
)

pytestmark = pytest.mark.integration

RADIOMETER_TIMESCALE_STEPS = [step for step, config in RUNNER_CONFIGS.items() if not config.is_camera_timescale]
CAMERA_TIMESCALE_STEPS = [step for step, config in RUNNER_CONFIGS.items() if config.is_camera_timescale]

# Leading L1B samples written as NaN, as the real files mark samples whose boresight misses the Earth.
N_OFF_EARTH = 2


@pytest.fixture(params=["local", "s3"])
def processing_area(request, tmp_path) -> tuple[Path | S3Path, Path | S3Path]:
    """The ``(input directory, dropbox)`` of a run, on local disk or in a mocked S3 bucket."""
    if request.param == "local":
        input_dir, dropbox = tmp_path / "inputs", tmp_path / "dropbox"
        input_dir.mkdir()
        dropbox.mkdir()
        return input_dir, dropbox
    bucket = request.getfixturevalue("create_mock_bucket")()
    return S3Path(f"s3://{bucket.name}/inputs"), S3Path(f"s3://{bucket.name}/dropbox")


@pytest.fixture
def fmatch_environment(monkeypatch, processing_area, fmatch_input_manifest):
    """Set up a processing step's environment, returning a function that writes a step's input manifest.

    The returned function sets ``PROCESSING_PATH`` and writes the input manifest for the step, ancillary granules
    included, with ``fmatch_input_manifest``.
    """
    input_dir, dropbox = processing_area

    def _stage(processing_step_id, *input_products: Path) -> Path | S3Path:
        monkeypatch.setenv("PROCESSING_PATH", str(dropbox))
        return fmatch_input_manifest(processing_step_id, *input_products, input_dir=input_dir)

    return _stage


@pytest.mark.parametrize("step", RADIOMETER_TIMESCALE_STEPS)
def test_radiometer_timescale_run_writes_product_and_output_manifest(
    step,
    tmp_path,
    processing_area,
    fmatch_environment,
    l1b_radiometer_file_factory,
    cf_cam_file_factory,
):
    """An L1B RAD-4CH manifest runs through the entrypoint to one FMATCH product and an output manifest naming it."""
    config = RUNNER_CONFIGS[step]
    _, dropbox = processing_area
    generated = tmp_path / "generated"
    generated.mkdir()
    l1b_file = l1b_radiometer_file_factory(n_footprints=20, n_invalid=N_OFF_EARTH, directory=generated)
    input_files = [l1b_file]
    on_earth = slice(N_OFF_EARTH, None)
    if config.cloud_fraction_product_id is not None:
        # CF-CAM covers every other on-Earth footprint, as the camera sees only part of the radiometer track.
        with xr.open_dataset(l1b_file) as l1b:
            covered_times = l1b[L1B_TIME_VARIABLE].values[on_earth][::2]
        input_files.append(cf_cam_file_factory(covered_times, directory=generated))
    manifest_path = fmatch_environment(step, *input_files)

    cli.main(["fmatch", str(manifest_path)])

    # The dropbox holds the output manifest and the one product it registers, and nothing else.
    written = list(dropbox.iterdir())
    output_manifest_paths = [path for path in written if MANIFEST_FILE_REGEX.match(path.name)]
    assert len(output_manifest_paths) == 1
    output_manifest = Manifest.from_file(output_manifest_paths[0])
    assert output_manifest.manifest_type == ManifestType.OUTPUT
    assert len(output_manifest.files) == 1
    product_path = output_manifest.files[0]
    assert sorted(path.name for path in written) == sorted([output_manifest_paths[0].name, Path(product_path).name])
    assert LiberaDataProductFilename.from_file_path(product_path).data_product_id.value == config.mode.value

    # Copied to local disk because xarray opens a file, not an S3 object.
    local_product = smart_copy_file(product_path, tmp_path / Path(product_path).name)
    with xr.open_dataset(local_product) as product, xr.open_dataset(l1b_file) as l1b:
        # Provenance names the L1B input and any CF-CAM input, then every listed granule under its manifest name, so
        # each active reader was handed its file. IGBP's is its zip, not the tile unpacked from it.
        input_granules = product.attrs["InputGranules"].split(",")
        assert input_granules[: len(input_files)] == [path.name for path in input_files]
        assert sorted(input_granules[len(input_files) :]) == sorted(
            FMATCH_STAGED_GRANULE_NAMES[ReaderRegistry.get(reader_key).PRODUCT_ID]
            for reader_key in ReaderRegistry.get_readers_for_mode(config.mode)
        )
        assert product.attrs["algorithm_version"] == version()

        # One product row per on-Earth L1B footprint, its time and pass-through columns copied from the L1B.
        np.testing.assert_array_equal(product[config.time_variable].values, l1b[L1B_TIME_VARIABLE].values[on_earth])
        for name in L1B_PASSTHROUGH_VARIABLES:
            np.testing.assert_array_equal(product[name].values, l1b[name].values[on_earth])

        # Aggregation ran on the listed granules: coverage and quality are set for every footprint, and in
        # FMATCH-IMAGER, which reads NISE, the NISE granule, which spans both polar grids, reaches some of them.
        assert np.isfinite(product["PSF_Coverage_Fraction"].values).all()
        assert np.isfinite(product["Quality_Flag"].values).all()
        if "NISE" in ReaderRegistry.get_readers_for_mode(config.mode):
            assert np.isfinite(product["NISE_Sea_Ice_Concentration"].values).any()

        # FMATCH-CAM carries the CF-CAM value of each footprint CF-CAM covers, and fill for the rest.
        if config.cloud_fraction_product_id is not None:
            expected = np.full(product.sizes[config.time_variable], np.nan, dtype=np.float32)
            expected[::2] = np.linspace(0.0, 100.0, expected[::2].size)
            # CF-CAM holds float32 fractions, so the converted percent differs from the float64 linspace in float32's
            # last place.
            np.testing.assert_allclose(product["Cloud_Fraction_Camera"].values, expected, rtol=1e-6)


@pytest.mark.parametrize("step", CAMERA_TIMESCALE_STEPS)
def test_camera_timescale_run_writes_unmatched_product_and_output_manifest(
    step, tmp_path, processing_area, fmatch_environment, cf_cam_camtime_file_factory
):
    """A CF-CAM-CAMTIME manifest runs through the entrypoint to one unmatched FMATCH product and its output manifest.

    The pseudo-footprints carry no spacecraft ephemeris, so the product passes the CF-CAM-CAMTIME values through and
    writes every external variable as fill, with every footprint flagged not matched.
    """
    # TODO[LIBSDC-943]: assert the aggregated columns, as the radiometer-timescale test does, once CF-CAM-CAMTIME
    #  carries the camera ephemeris.
    config = RUNNER_CONFIGS[step]
    _, dropbox = processing_area
    generated = tmp_path / "generated"
    generated.mkdir()
    cf_cam_camtime_file = cf_cam_camtime_file_factory(n_images=2, directory=generated)
    manifest_path = fmatch_environment(step, cf_cam_camtime_file)

    cli.main(["fmatch", str(manifest_path)])

    written = list(dropbox.iterdir())
    output_manifest_paths = [path for path in written if MANIFEST_FILE_REGEX.match(path.name)]
    assert len(output_manifest_paths) == 1
    output_manifest = Manifest.from_file(output_manifest_paths[0])
    assert len(output_manifest.files) == 1
    product_path = output_manifest.files[0]
    assert LiberaDataProductFilename.from_file_path(product_path).data_product_id.value == config.mode.value

    local_product = smart_copy_file(product_path, tmp_path / Path(product_path).name)
    with xr.open_dataset(local_product) as product, xr.open_dataset(cf_cam_camtime_file) as cf_dataset:
        # The ancillary granules were checked but not read, so provenance names the CF-CAM-CAMTIME input alone.
        assert product.attrs["InputGranules"] == cf_cam_camtime_file.name
        assert product.attrs["Matching_Status"].startswith("Not matched")
        real = np.isfinite(product["Latitude"].values)
        np.testing.assert_allclose(product["Latitude"].values[real], cf_dataset["Latitude"].values[real], rtol=1e-6)
        assert (product["Quality_Flag"].values[real] & int(FmatchCoverageFlag.NOT_MATCHED)).all()
        assert np.isnan(product["PSF_Coverage_Fraction"].values).all()


def _libera_inputs(
    step: ProcessingStepIdentifier,
    directory: Path,
    l1b_radiometer_file_factory,
    cf_cam_file_factory,
    cf_cam_camtime_file_factory,
) -> list[Path]:
    """Write the Libera input files of ``step``: CF-CAM-CAMTIME, or the L1B with the CF-CAM of its cloud fraction."""
    config = RUNNER_CONFIGS[step]
    if config.is_camera_timescale:
        return [cf_cam_camtime_file_factory(n_images=2, directory=directory)]
    l1b_file = l1b_radiometer_file_factory(n_footprints=20, n_invalid=N_OFF_EARTH, directory=directory)
    if config.cloud_fraction_product_id is None:
        return [l1b_file]
    with xr.open_dataset(l1b_file) as l1b:
        covered_times = l1b[L1B_TIME_VARIABLE].values[N_OFF_EARTH:][::2]
    return [l1b_file, cf_cam_file_factory(covered_times, directory=directory)]


@pytest.mark.parametrize("step", list(FMATCH_DAG_EXTERNAL_INPUTS))
def test_archived_day_manifest_run_writes_product_and_output_manifest(
    step,
    tmp_path,
    monkeypatch,
    create_mock_bucket,
    fmatch_archived_day_manifest,
    l1b_radiometer_file_factory,
    cf_cam_file_factory,
    cf_cam_camtime_file_factory,
):
    """A manifest listing a day of each external product a step takes runs through the entrypoint to its product.

    A production run's manifest lists the day's file of each daily external product, the MODIS-IGBP zip, and one file
    for each of the day's 24 hours of each hourly product, all at archive paths in S3. If the runner mis-selected a
    product's files, or could not read 24 hourly granules of one product, the run would fail or leave granules out.

    For each step, writes the step's synthetic Libera inputs and has ``fmatch_archived_day_manifest`` archive them,
    with the real granules of 2026-06-11 and the hourly ones copied onto each hour, at their prefixed paths in a mocked
    S3 bucket and list them in a manifest. Runs the entrypoint on it and asserts the dropbox holds one output
    manifest, which records the input manifest's files, and the one product it names, of the step's product ID. For a
    radiometer-timescale step, ``InputGranules`` must name the Libera inputs and then exactly the listed granules of
    every product the step's readers read, which for FMATCH-IMAGER includes 24 CERES SSF and 24 CLDPIX granules, and
    every coverage fraction must be finite. For the camera-timescale step it must name the CF-CAM-CAMTIME input alone,
    and ``Matching_Status`` must say the product is not matched.
    """
    config = RUNNER_CONFIGS[step]
    bucket = create_mock_bucket()
    archive_root, dropbox = S3Path(f"s3://{bucket.name}/archive"), S3Path(f"s3://{bucket.name}/dropbox")
    monkeypatch.setenv("PROCESSING_PATH", str(dropbox))
    generated = tmp_path / "generated"
    generated.mkdir()
    libera_inputs = _libera_inputs(
        step, generated, l1b_radiometer_file_factory, cf_cam_file_factory, cf_cam_camtime_file_factory
    )
    manifest_path, listed = fmatch_archived_day_manifest(step, *libera_inputs, archive_root=archive_root)
    for hourly_product in (DataProductIdentifier.anc_ceres_noaa20_ssf, DataProductIdentifier.anc_ceres_noaa20_cldpix):
        if hourly_product in listed:
            assert len(set(listed[hourly_product])) == 24

    cli.main(["fmatch", str(manifest_path)])

    written = list(dropbox.iterdir())
    output_manifest_paths = [path for path in written if MANIFEST_FILE_REGEX.match(path.name)]
    assert len(output_manifest_paths) == 1
    output_manifest = Manifest.from_file(output_manifest_paths[0])
    assert output_manifest.configuration["input_manifest_files"] == Manifest.from_file(manifest_path).files
    assert len(output_manifest.files) == 1
    product_path = output_manifest.files[0]
    assert sorted(path.name for path in written) == sorted([output_manifest_paths[0].name, Path(product_path).name])
    assert LiberaDataProductFilename.from_file_path(product_path).data_product_id.value == config.mode.value

    local_product = smart_copy_file(product_path, tmp_path / Path(product_path).name)
    with xr.open_dataset(local_product) as product:
        input_granules = product.attrs["InputGranules"].split(",")
        if config.is_camera_timescale:
            # TODO[LIBSDC-943]: expect the ancillary granules here once CF-CAM-CAMTIME carries the camera ephemeris.
            assert input_granules == [libera_inputs[0].name]
            assert product.attrs["Matching_Status"].startswith("Not matched")
            return
        read_products = {
            ReaderRegistry.get(reader_key).PRODUCT_ID for reader_key in ReaderRegistry.get_readers_for_mode(config.mode)
        }
        assert input_granules[: len(libera_inputs)] == [path.name for path in libera_inputs]
        assert sorted(input_granules[len(libera_inputs) :]) == sorted(
            name for product_id in read_products for name in listed[product_id]
        )
        assert np.isfinite(product["PSF_Coverage_Fraction"].values).all()


def test_archived_day_manifest_without_igbp_fails_naming_it(
    tmp_path, monkeypatch, fmatch_archived_day_manifest, l1b_radiometer_file_factory, cf_cam_file_factory
):
    """An FMATCH-CAM manifest that lists no MODIS-IGBP granule fails with an error naming the product.

    MODIS-IGBP is the one external product FMATCH-CAM reads, and the runner refuses a manifest that lacks a product
    its mode reads. The person who wrote the manifest needs the error to say which product to add.

    Writes the L1B and CF-CAM inputs and has ``fmatch_archived_day_manifest`` write the step's manifest on local disk
    with MODIS-IGBP left out, runs the entrypoint on it, and asserts ``FmatchInputError`` whose message contains
    ``MODIS-IGBP``.
    """
    step = ProcessingStepIdentifier.aux_fmatch_cam
    archive_root, dropbox = tmp_path / "archive", tmp_path / "dropbox"
    dropbox.mkdir()
    monkeypatch.setenv("PROCESSING_PATH", str(dropbox))
    generated = tmp_path / "generated"
    generated.mkdir()
    libera_inputs = _libera_inputs(step, generated, l1b_radiometer_file_factory, cf_cam_file_factory, None)
    manifest_path, _ = fmatch_archived_day_manifest(
        step, *libera_inputs, archive_root=archive_root, omit=(DataProductIdentifier.anc_modis_igbp,)
    )

    with pytest.raises(FmatchInputError, match="MODIS-IGBP"):
        cli.main(["fmatch", str(manifest_path)])


def test_imager_run_accepts_the_neighbouring_days_of_every_daily_product(
    tmp_path, processing_area, fmatch_environment, l1b_radiometer_file_factory, fmatch_real_ancillary_granules
):
    """An FMATCH-IMAGER manifest listing VIIRS AOD for D-1 to D+1 and NISE for D to D+2 runs and lists every granule.

    A production manifest lists VIIRS AOD for the day before, the day and the day after the footprints' day, and NISE,
    whose file of a date holds data from before that date, for the day and the two days after, so a footprint near
    midnight can take the neighbouring day's observation; a date check that rejected those files would fail the run.
    Which granule a reader selects is covered by ``TestVIIRSAODReaderNearestDay`` and ``TestNISEObservationTime``.

    Lists day-shifted copies of the real AOD granule for 2026-06-10 and 2026-06-12 and of the real NISE granule for
    2026-06-12 and 2026-06-13 beside the staged 2026-06-11 granules, runs the entrypoint, and asserts the run
    completes, the product's ``InputGranules`` names all six granules, and every coverage fraction is finite.
    """
    _, dropbox = processing_area
    generated = tmp_path / "generated"
    generated.mkdir()
    l1b_file = l1b_radiometer_file_factory(n_footprints=20, n_invalid=N_OFF_EARTH, directory=generated)
    neighbours = [
        aod_on_day(fmatch_real_ancillary_granules["VIIRS_AOD"], generated, np.datetime64("2026-06-10")),
        aod_on_day(fmatch_real_ancillary_granules["VIIRS_AOD"], generated, np.datetime64("2026-06-12")),
        nise_on_day(fmatch_real_ancillary_granules["NISE"], generated, np.datetime64("2026-06-12")),
        nise_on_day(fmatch_real_ancillary_granules["NISE"], generated, np.datetime64("2026-06-13")),
    ]
    manifest_path = fmatch_environment(ProcessingStepIdentifier.aux_fmatch_imager, l1b_file, *neighbours)

    cli.main(["fmatch", str(manifest_path)])

    output_manifest_path = next(path for path in dropbox.iterdir() if MANIFEST_FILE_REGEX.match(path.name))
    product_path = Manifest.from_file(output_manifest_path).files[0]
    local_product = smart_copy_file(product_path, tmp_path / Path(product_path).name)
    with xr.open_dataset(local_product) as product:
        input_granules = set(product.attrs["InputGranules"].split(","))
        coverage = product["PSF_Coverage_Fraction"].values
    staged_d = {
        FMATCH_STAGED_GRANULE_NAMES[DataProductIdentifier.anc_viirs_noaa20_aod],
        FMATCH_STAGED_GRANULE_NAMES[DataProductIdentifier.anc_nsidc_ice_snow],
    }
    assert {path.name for path in neighbours} | staged_d <= input_granules
    assert np.isfinite(coverage).all()


@pytest.mark.parametrize("step", list(FMATCH_DAG_EXTERNAL_INPUTS))
def test_day_window_manifest_run_writes_product_and_output_manifest(
    step,
    tmp_path,
    monkeypatch,
    create_mock_bucket,
    fmatch_day_window_manifest,
    l1b_radiometer_file_factory,
    cf_cam_file_factory,
    cf_cam_camtime_file_factory,
):
    """A manifest listing three days of each external product a step takes runs through the entrypoint to its product.

    A production run's manifest lists each daily and hourly external product for the day before, the day of and the
    day after the Libera input's day (NISE for the day and the two days after), whatever part of that day the input
    covers. If the runner refused a granule of such a manifest, as a date check measured from the footprint times
    would refuse the neighbouring days' hourly granules, the run would fail and write no product.

    For each step, writes the step's synthetic Libera inputs (the L1B's footprints lie in the first fifth of a second
    of 2026-06-11) and has ``fmatch_day_window_manifest`` archive them, with the real granules moved onto each listed
    day, at their prefixed paths in a mocked S3 bucket and list them in a manifest. Runs the entrypoint on it and
    asserts the dropbox holds one output manifest, which records the input manifest's files, and the one product it
    names, of the step's product ID. For a radiometer-timescale step, ``InputGranules`` must name the Libera inputs
    and then exactly the listed granules of every product the step's readers read, and every coverage fraction must
    be finite. For the camera-timescale step it must name the CF-CAM-CAMTIME input alone, and ``Matching_Status``
    must say the product is not matched.
    """
    config = RUNNER_CONFIGS[step]
    bucket = create_mock_bucket()
    archive_root, dropbox = S3Path(f"s3://{bucket.name}/archive"), S3Path(f"s3://{bucket.name}/dropbox")
    monkeypatch.setenv("PROCESSING_PATH", str(dropbox))
    generated = tmp_path / "generated"
    generated.mkdir()
    libera_inputs = _libera_inputs(
        step, generated, l1b_radiometer_file_factory, cf_cam_file_factory, cf_cam_camtime_file_factory
    )
    manifest_path, listed = fmatch_day_window_manifest(step, *libera_inputs, archive_root=archive_root)

    cli.main(["fmatch", str(manifest_path)])

    written = list(dropbox.iterdir())
    output_manifest_paths = [path for path in written if MANIFEST_FILE_REGEX.match(path.name)]
    assert len(output_manifest_paths) == 1
    output_manifest = Manifest.from_file(output_manifest_paths[0])
    assert output_manifest.configuration["input_manifest_files"] == Manifest.from_file(manifest_path).files
    assert len(output_manifest.files) == 1
    product_path = output_manifest.files[0]
    assert sorted(path.name for path in written) == sorted([output_manifest_paths[0].name, Path(product_path).name])
    assert LiberaDataProductFilename.from_file_path(product_path).data_product_id.value == config.mode.value

    local_product = smart_copy_file(product_path, tmp_path / Path(product_path).name)
    with xr.open_dataset(local_product) as product:
        input_granules = product.attrs["InputGranules"].split(",")
        if config.is_camera_timescale:
            # TODO[LIBSDC-943]: expect the ancillary granules here once CF-CAM-CAMTIME carries the camera ephemeris.
            assert input_granules == [libera_inputs[0].name]
            assert product.attrs["Matching_Status"].startswith("Not matched")
            return
        read_products = {
            ReaderRegistry.get(reader_key).PRODUCT_ID for reader_key in ReaderRegistry.get_readers_for_mode(config.mode)
        }
        assert input_granules[: len(libera_inputs)] == [path.name for path in libera_inputs]
        assert sorted(input_granules[len(libera_inputs) :]) == sorted(
            name for product_id in read_products for name in listed[product_id]
        )
        assert np.isfinite(product["PSF_Coverage_Fraction"].values).all()
