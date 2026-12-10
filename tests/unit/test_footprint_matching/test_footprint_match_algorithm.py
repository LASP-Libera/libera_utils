"""Unit tests for ``footprint_match_algorithm``: the processing step dispatch, the input selection, the
camera-timescale inputs and the manifest-driven runner."""

import logging
import re
import shutil
import zipfile
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr
from cloudpathlib import S3Path

from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.footprint_matching import footprint_match_algorithm
from libera_utils.footprint_matching.footprint_match_algorithm import (
    RUNNER_CONFIGS,
    CloudFractionTimeMismatchError,
    RadiometerCloudFraction,
    _load_camtime_footprints,
    _materialize_ancillary_inputs,
    ancillary_inputs_by_reader,
    check_ancillary_granule_dates,
    create_and_write_data_product,
    load_cf_cam_cloud_fraction,
    load_l1b_radiometer_inputs,
    manifest_files_by_product_id,
    resolve_runner_config,
    run_algorithm,
    run_footprint_matching,
)
from libera_utils.footprint_matching.product import FmatchInputError
from libera_utils.footprint_matching.readers.registry import ReaderRegistry
from libera_utils.footprint_matching.types import FmatchCoverageFlag, OperationalMode
from libera_utils.io.filenaming import LiberaDataProductFilename
from libera_utils.io.manifest import (
    PROCESSING_STEP_ID_CONFIGURATION_KEY,
    Manifest,
    ManifestType,
    ProcessingStepIdMismatchError,
)
from tests.plugins.manifest_fixtures import FMATCH_STAGED_GRANULE_NAMES, FMATCH_STAGED_IGBP_TILE_NAME

# The shortened real CF-CAM granule under tests/test_data/footprint_matching; its README says what was kept.
REAL_CF_CAM_FILE = "LIBERA_L2_CF-CAM_V0-1-0_20260712T032817_20260712T032827_R26294210139_subset.nc"

CAM = ProcessingStepIdentifier.aux_fmatch_cam
CAM_CAMTIME = ProcessingStepIdentifier.aux_fmatch_cam_camtime
IMAGER = ProcessingStepIdentifier.aux_fmatch_imager
IMAGER_CAMTIME = ProcessingStepIdentifier.aux_fmatch_imager_camtime


@pytest.fixture
def ancillary_manifest(tmp_path, generate_input_manifest_local, stage_fmatch_ancillary_granules):
    """Factory writing an input manifest for a step, listing the given inputs and an empty granule per active reader."""

    def _write(step: ProcessingStepIdentifier, *input_files):
        granules = stage_fmatch_ancillary_granules(tmp_path / "ancillary", RUNNER_CONFIGS[step].mode, empty=True)
        return generate_input_manifest_local(*input_files, *granules.values(), configuration=_step_configuration(step))

    return _write


def _step_configuration(step: ProcessingStepIdentifier) -> dict:
    return {PROCESSING_STEP_ID_CONFIGURATION_KEY: str(step)}


class TestResolveRunnerConfig:
    """The input manifest's configuration, or the command line, names the processing step whose config runs."""

    @pytest.mark.parametrize("step", list(RUNNER_CONFIGS))
    def test_manifest_step_selects_its_config(self, step):
        manifest = Manifest(manifest_type=ManifestType.INPUT, configuration=_step_configuration(step))
        assert resolve_runner_config(manifest) is RUNNER_CONFIGS[step]

    @pytest.mark.parametrize("step", [IMAGER, str(IMAGER)])
    def test_command_line_step_selects_its_config(self, step):
        manifest = Manifest(manifest_type=ManifestType.INPUT)
        assert resolve_runner_config(manifest, step) is RUNNER_CONFIGS[IMAGER]

    def test_matching_steps_select_the_config(self):
        manifest = Manifest(manifest_type=ManifestType.INPUT, configuration=_step_configuration(CAM))
        assert resolve_runner_config(manifest, str(CAM)) is RUNNER_CONFIGS[CAM]

    def test_different_steps_raise(self):
        manifest = Manifest(manifest_type=ManifestType.INPUT, configuration=_step_configuration(CAM))
        with pytest.raises(ProcessingStepIdMismatchError, match="aux-fmatch-cam.*aux-fmatch-imager"):
            resolve_runner_config(manifest, IMAGER)

    def test_no_step_raises(self):
        with pytest.raises(ValueError, match="processing_step_id"):
            resolve_runner_config(Manifest(manifest_type=ManifestType.INPUT))

    @pytest.mark.parametrize("value", [str(ProcessingStepIdentifier.aux_scene_id_cam), "cam"])
    def test_step_that_is_not_fmatch_raises(self, value):
        manifest = Manifest(
            manifest_type=ManifestType.INPUT, configuration={PROCESSING_STEP_ID_CONFIGURATION_KEY: value}
        )
        with pytest.raises(ValueError, match="not a FMATCH processing step"):
            resolve_runner_config(manifest)


class TestCameraTimescaleInputs:
    """Both camera-timescale runners read their pseudo-footprints from CF-CAM-CAMTIME."""

    @pytest.mark.parametrize("step", [CAM_CAMTIME, IMAGER_CAMTIME])
    def test_input_product_is_cf_cam_camtime(self, step):
        assert RUNNER_CONFIGS[step].input_product_id is DataProductIdentifier.l2_cf_cam_camtime

    def test_cam_camtime_loader_aligns_cloud_fraction_with_footprints(
        self, cf_cam_camtime_file_factory, cf_cam_camtime_dataset_factory
    ):
        """The CF-CAM-CAMTIME cloud fraction is converted to percent and kept for the real cells only."""
        cf_file = cf_cam_camtime_file_factory(n_images=2, n_pixels_x=2, n_pixels_y=2, n_padded=3)

        footprints, cloud_fraction = _load_camtime_footprints(cf_file, with_cloud_fraction=True)

        assert len(footprints) == 5
        expected = cf_cam_camtime_dataset_factory(n_images=2, n_pixels_x=2, n_pixels_y=2)["cam_cloud_fraction"].values
        np.testing.assert_allclose(cloud_fraction, 100.0 * expected.ravel()[:5], rtol=1e-6)

    def test_imager_camtime_loader_reads_no_cloud_fraction(self, cf_cam_camtime_file_factory):
        cf_file = cf_cam_camtime_file_factory(n_images=1)

        footprints, cloud_fraction = _load_camtime_footprints(cf_file, with_cloud_fraction=False)

        assert len(footprints) == 9
        assert cloud_fraction is None

    def test_cam_camtime_loader_raises_without_cloud_fraction(self, cf_cam_camtime_file_factory):
        cf_file = cf_cam_camtime_file_factory(with_cloud_fraction=False)

        with pytest.raises(FmatchInputError, match="no cam_cloud_fraction variable"):
            _load_camtime_footprints(cf_file, with_cloud_fraction=True)

    @pytest.mark.parametrize("units", [None, "percent", "%"])
    def test_cam_camtime_loader_rejects_a_cloud_fraction_not_a_fraction(self, cf_cam_camtime_file_factory, units):
        """A CF-CAM-CAMTIME ``cam_cloud_fraction`` stating no unit, or one other than ``1``, raises.

        FMATCH-CAM-CAMTIME converts the fraction to the percent ``Cloud_Fraction_Camera``, so a value already in
        percent would be published as a cloud fraction 100 times too large.
        """
        cf_file = cf_cam_camtime_file_factory(cloud_fraction_units=units)

        with pytest.raises(FmatchInputError, match=rf"states units {units!r} for cam_cloud_fraction"):
            _load_camtime_footprints(cf_file, with_cloud_fraction=True)

    def test_imager_camtime_loader_does_not_check_the_cloud_fraction_units(self, cf_cam_camtime_file_factory):
        cf_file = cf_cam_camtime_file_factory(n_images=1, cloud_fraction_units=None)

        footprints, cloud_fraction = _load_camtime_footprints(cf_file, with_cloud_fraction=False)

        assert len(footprints) == 9
        assert cloud_fraction is None

    @pytest.mark.parametrize("step", list(RUNNER_CONFIGS))
    def test_only_cam_camtime_reads_the_camtime_cloud_fraction(self, step):
        assert RUNNER_CONFIGS[step].reads_camtime_cloud_fraction is (step is CAM_CAMTIME)

    @pytest.mark.parametrize("step", [CAM_CAMTIME, IMAGER_CAMTIME])
    def test_run_reads_the_cloud_fraction_as_its_config_says(self, step, cf_cam_camtime_file_factory):
        cf_file = cf_cam_camtime_file_factory(n_images=1)

        footprints, cloud_fraction = run_footprint_matching(cf_file, RUNNER_CONFIGS[step])

        assert len(footprints) == 9
        assert (cloud_fraction is not None) is RUNNER_CONFIGS[step].reads_camtime_cloud_fraction

    @pytest.mark.parametrize("step", [CAM_CAMTIME, IMAGER_CAMTIME])
    def test_camtime_product_is_written_unmatched(
        self, tmp_path, step, caplog, monkeypatch, cf_cam_camtime_file_factory, stage_fmatch_ancillary_granules
    ):
        # TODO[LIBSDC-943]: assert the aggregated product once CF-CAM-CAMTIME carries the camera ephemeris.
        checked = []
        monkeypatch.setattr(
            footprint_match_algorithm, "check_ancillary_granule_dates", lambda *args: checked.append(args)
        )
        cf_file = cf_cam_camtime_file_factory(n_images=2, n_padded=1)
        config = RUNNER_CONFIGS[step]
        staged = stage_fmatch_ancillary_granules(tmp_path / "ancillary", config.mode, empty=True)
        ancillary_inputs = ancillary_inputs_by_reader(
            {product_id: [str(path)] for product_id, path in staged.items()}, config.mode
        )

        with caplog.at_level(logging.WARNING):
            written = create_and_write_data_product(
                cf_file, tmp_path, config, ancillary_inputs, ancillary_granule_names=[p.name for p in staged.values()]
            )

        # The ancillary granules are still date-checked, but not read or recorded as inputs.
        assert [args[0] for args in checked] == [ancillary_inputs]
        assert any("unmatched" in record.getMessage() for record in caplog.records)
        with xr.open_dataset(written.path) as dataset:
            assert dataset.attrs["InputGranules"] == Path(cf_file).name
            real = np.isfinite(dataset["Latitude"].values)
            assert not real.all()  # the padded cell
            flags = dataset["Quality_Flag"].values
            assert (flags[real] & int(FmatchCoverageFlag.NOT_MATCHED)).all()
            assert not flags[~real].any()
            assert np.isnan(dataset["PSF_Coverage_Fraction"].values).all()

    def test_input_missing_pseudofootprint_variables_fails_the_run(self, tmp_path, cf_cam_camtime_dataset_factory):
        dataset = cf_cam_camtime_dataset_factory().drop_vars("PSF_Bbox_Flags")
        cf_file = tmp_path / "cf.nc"
        dataset.to_netcdf(cf_file)

        with pytest.raises(FmatchInputError, match="PSF_Bbox_Flags"):
            create_and_write_data_product(
                cf_file, tmp_path, RUNNER_CONFIGS[CAM_CAMTIME], {}, ancillary_granule_names=[]
            )


class TestAncillaryInputsByReader:
    """Each active reader is given the manifest's granules of the product it reads."""

    MODE = OperationalMode.IMAGER_CAMTIME

    @pytest.fixture
    def files_by_product(self) -> dict[DataProductIdentifier, list[str]]:
        """One S3 granule of the product of each reader active for ``MODE``, named in the product's form."""
        return {
            product_id: [f"s3://bucket/{FMATCH_STAGED_GRANULE_NAMES[product_id]}"]
            for product_id in (
                ReaderRegistry.get(reader_key).PRODUCT_ID
                for reader_key in ReaderRegistry.get_readers_for_mode(self.MODE)
            )
        }

    def test_every_active_reader_gets_its_products_granules(self, files_by_product):
        resolved = ancillary_inputs_by_reader(files_by_product, self.MODE)

        assert list(resolved) == sorted(ReaderRegistry.get_readers_for_mode(self.MODE))
        for reader_key, granules in resolved.items():
            assert granules == [S3Path(path) for path in files_by_product[ReaderRegistry.get(reader_key).PRODUCT_ID]]

    def test_every_granule_of_the_product_is_kept_in_order(self, files_by_product, tmp_path):
        local = tmp_path / "NISE_AMSR2_20260611.HDFEOS"
        files_by_product[DataProductIdentifier.anc_nsidc_ice_snow].append(str(local))

        resolved = ancillary_inputs_by_reader(files_by_product, self.MODE)

        assert resolved["NISE"] == [
            S3Path(f"s3://bucket/{FMATCH_STAGED_GRANULE_NAMES[DataProductIdentifier.anc_nsidc_ice_snow]}"),
            local,
        ]

    @pytest.mark.parametrize(
        ("reader_key", "names"),
        [
            ("NISE", ["NISE_AMSR2_20260610.HDFEOS", "NISE_AMSR2_20260611.HDFEOS", "NISE_AMSR2_20260612.HDFEOS"]),
            (
                "VIIRS_AOD",
                [
                    "AERDB_D3_VIIRS_NOAA20.A2026161.021.2026165001045.nc",
                    "AERDB_D3_VIIRS_NOAA20.A2026162.021.2026166001045.nc",
                    "AERDB_D3_VIIRS_NOAA20.A2026163.021.2026167001045.nc",
                ],
            ),
            (
                "CERES_SSF",
                [
                    "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.2026061023.nc",
                    "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.2026061100.nc",
                    "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.2026061200.nc",
                ],
            ),
        ],
    )
    def test_each_reader_gets_the_granules_of_every_listed_day(self, files_by_product, reader_key, names):
        """``ancillary_inputs_by_reader`` gives a reader every granule the manifest lists for its product, on every day.

        An ancillary product is data from another provider that is matched to the Libera footprints, and a granule is
        one file of it. A run's manifest lists three days of each daily and hourly product, so that a footprint near
        midnight can take the neighbouring day's observation. If only one of those files reached the reader, such a
        footprint would be matched to an observation up to a day farther from it, with no error.

        Each case replaces one product's manifest entry with three S3 paths: NISE daily files and VIIRS AOD daily files
        on three consecutive days, and CERES SSF hourly files (23:00 on one day and 00:00 on the next two). The reader
        of that product must be given all three, as S3 paths, in the manifest's order.
        """
        files_by_product[ReaderRegistry.get(reader_key).PRODUCT_ID] = [f"s3://bucket/{name}" for name in names]

        resolved = ancillary_inputs_by_reader(files_by_product, self.MODE)

        assert resolved[reader_key] == [S3Path(f"s3://bucket/{name}") for name in names]

    def test_product_no_active_reader_reads_is_not_used(self, files_by_product):
        files_by_product[DataProductIdentifier.anc_era5_pressure_level] = ["s3://bucket/era5_pressure.nc"]

        assert "ERA5_Pressure" not in ancillary_inputs_by_reader(files_by_product, self.MODE)

    def test_active_readers_without_granules_raise_naming_each_product(self, files_by_product):
        del files_by_product[DataProductIdentifier.anc_nsidc_ice_snow]
        del files_by_product[DataProductIdentifier.anc_modis_igbp]

        with pytest.raises(
            FmatchInputError, match=r"no granule of MODIS-IGBP \(reader IGBP\), NSIDC-ICE-SNOW \(reader NISE\)"
        ):
            ancillary_inputs_by_reader(files_by_product, self.MODE)


class TestMaterializeAncillaryInputs:
    """S3 ancillary granules are copied to local disk for the readers; local granules are not copied."""

    def test_s3_granule_is_copied_and_local_granule_passes_through(
        self, tmp_path, create_mock_bucket, write_file_to_s3
    ):
        bucket = create_mock_bucket()
        source = tmp_path / "tile.hdf"
        source.write_bytes(b"igbp granule")
        s3_granule = S3Path(f"s3://{bucket.name}/igbp/tile.hdf")
        write_file_to_s3(source, s3_granule)
        local_granule = tmp_path / "era5.nc"
        local_granule.touch()
        local_dir = tmp_path / "local"

        local = _materialize_ancillary_inputs({"IGBP": [s3_granule], "ERA5_Surface": [local_granule]}, local_dir)

        assert local == {"IGBP": [local_dir / "IGBP" / "tile.hdf"], "ERA5_Surface": [local_granule]}
        assert (local_dir / "IGBP" / "tile.hdf").read_bytes() == b"igbp granule"


IGBP_ARCHIVE_NAME = "MODIS-IGBP_061_2025_R20261020T120000000000.zip"


def _write_zip(path: Path, entries: dict[str, bytes]) -> Path:
    """Write a zip at ``path`` holding each entry's bytes under its name, and return ``path``."""
    with zipfile.ZipFile(path, "w") as zip_file:
        for name, data in entries.items():
            zip_file.writestr(name, data)
    return path


class TestUnpackVersionArchives:
    """A version archive is replaced by the product's files it holds, unpacked once to local disk."""

    @pytest.fixture
    def igbp_tile(self, fmatch_real_ancillary_granules) -> tuple[str, bytes]:
        """The real IGBP sample's upstream name and bytes."""
        sample = fmatch_real_ancillary_granules["IGBP"]
        return sample.name.replace("_subset", ""), sample.read_bytes()

    def test_local_archive_unpacks_only_the_products_files(self, tmp_path, igbp_tile):
        tile_name, tile_bytes = igbp_tile
        archive = _write_zip(
            tmp_path / IGBP_ARCHIVE_NAME,
            {f"2025/{tile_name}": tile_bytes, "2025/00README.txt": b"readme", "2025/browse.png": b"png"},
        )
        local_dir = tmp_path / "local"

        local = _materialize_ancillary_inputs({"IGBP": [archive]}, local_dir)

        assert local == {"IGBP": [local_dir / "IGBP" / tile_name]}
        assert (local_dir / "IGBP" / tile_name).read_bytes() == tile_bytes
        assert sorted(p.name for p in (local_dir / "IGBP").iterdir()) == [tile_name]

    def test_local_archive_is_not_deleted(self, tmp_path, igbp_tile):
        tile_name, tile_bytes = igbp_tile
        archive = _write_zip(tmp_path / IGBP_ARCHIVE_NAME, {tile_name: tile_bytes})

        _materialize_ancillary_inputs({"IGBP": [archive]}, tmp_path / "local")

        with zipfile.ZipFile(archive) as zip_file:
            assert zip_file.namelist() == [tile_name]

    def test_unpacked_tile_reads_as_the_sample(self, tmp_path, igbp_tile, fmatch_real_ancillary_granules):
        tile_name, tile_bytes = igbp_tile
        archive = _write_zip(tmp_path / IGBP_ARCHIVE_NAME, {tile_name: tile_bytes})
        reader = ReaderRegistry.get("IGBP")

        local = _materialize_ancillary_inputs({"IGBP": [archive]}, tmp_path / "local")

        unpacked = reader(local["IGBP"])._load_native()
        sample = reader([fmatch_real_ancillary_granules["IGBP"]])._load_native()
        np.testing.assert_array_equal(unpacked.data, sample.data)

    def test_s3_archive_is_copied_unpacked_and_its_copy_deleted(
        self, tmp_path, igbp_tile, create_mock_bucket, write_file_to_s3
    ):
        tile_name, tile_bytes = igbp_tile
        bucket = create_mock_bucket()
        s3_archive = S3Path(f"s3://{bucket.name}/MODIS-IGBP/2025/{IGBP_ARCHIVE_NAME}")
        write_file_to_s3(_write_zip(tmp_path / IGBP_ARCHIVE_NAME, {tile_name: tile_bytes}), s3_archive)
        local_dir = tmp_path / "local"

        local = _materialize_ancillary_inputs({"IGBP": [s3_archive]}, local_dir)

        assert local == {"IGBP": [local_dir / "IGBP" / tile_name]}
        assert (local_dir / "IGBP" / tile_name).read_bytes() == tile_bytes
        assert not (local_dir / "IGBP" / IGBP_ARCHIVE_NAME).exists()

    def test_archive_among_other_granules_raises(self, tmp_path, igbp_tile):
        tile_name, tile_bytes = igbp_tile
        archive = _write_zip(tmp_path / IGBP_ARCHIVE_NAME, {tile_name: tile_bytes})
        loose_tile = tmp_path / tile_name
        loose_tile.write_bytes(tile_bytes)

        with pytest.raises(FmatchInputError, match="must be the reader's only granule"):
            _materialize_ancillary_inputs({"IGBP": [archive, loose_tile]}, tmp_path / "local")

    def test_archive_without_the_products_files_raises(self, tmp_path):
        archive = _write_zip(tmp_path / IGBP_ARCHIVE_NAME, {"00README.txt": b"readme"})

        with pytest.raises(FmatchInputError, match="holds no MODIS-IGBP file"):
            _materialize_ancillary_inputs({"IGBP": [archive]}, tmp_path / "local")

    def test_archive_holding_one_name_twice_raises(self, tmp_path, igbp_tile):
        tile_name, tile_bytes = igbp_tile
        archive = _write_zip(tmp_path / IGBP_ARCHIVE_NAME, {f"a/{tile_name}": tile_bytes, f"b/{tile_name}": tile_bytes})

        with pytest.raises(FmatchInputError, match="twice"):
            _materialize_ancillary_inputs({"IGBP": [archive]}, tmp_path / "local")

    @pytest.mark.parametrize(
        "other_tile",
        [
            pytest.param("MCD12Q1.A2023001.h21v08.061.2024200000000.hdf", id="other-map-year"),
            pytest.param("MCD12Q1.A2025001.h21v08.062.2026293135651.hdf", id="other-collection"),
        ],
    )
    def test_archive_of_more_than_one_release_raises(self, tmp_path, other_tile):
        archive = _write_zip(
            tmp_path / IGBP_ARCHIVE_NAME,
            {"MCD12Q1.A2025001.h21v07.061.2026293135651.hdf": b"tile", other_tile: b"tile"},
        )

        with pytest.raises(FmatchInputError, match="more than one release"):
            _materialize_ancillary_inputs({"IGBP": [archive]}, tmp_path / "local")

    @pytest.mark.parametrize(
        ("tile", "held"),
        [
            pytest.param(
                "MCD12Q1.A2024001.h21v07.061.2025205222320.hdf", "collection 061, map year 2024", id="other-map-year"
            ),
            pytest.param(
                "MCD12Q1.A2025001.h21v07.062.2026293135651.hdf", "collection 062, map year 2025", id="other-collection"
            ),
        ],
    )
    def test_archive_whose_tiles_are_not_the_release_it_names_raises(self, tmp_path, tile, held):
        """An IGBP archive must hold the collection and map year its name gives.

        The archive's name decides which year of observations the land cover is used for, and nothing else in the
        system opens the tiles. If a mislabelled archive were accepted, a product would be built from another
        year's map, or another collection's, with no sign of it in the product or its records.

        Each case zips one tile that disagrees with the archive's name (collection 061, map year 2025) in one
        field, and expects the run to stop with an error that names both the year or collection in the name and
        the one in the tiles.
        """
        archive = _write_zip(tmp_path / IGBP_ARCHIVE_NAME, {tile: b"tile"})

        with pytest.raises(
            FmatchInputError, match=f"named for collection 061, map year 2025, but holds tiles of {held}"
        ):
            _materialize_ancillary_inputs({"IGBP": [archive]}, tmp_path / "local")

    def test_archive_member_in_the_tile_form_that_does_not_parse_raises(self, tmp_path):
        archive = _write_zip(tmp_path / IGBP_ARCHIVE_NAME, {"MCD12Q1.A2025400.h21v07.061.2026293135651.hdf": b"tile"})

        with pytest.raises(FmatchInputError, match=r"MCD12Q1\.A2025400.*does not parse"):
            _materialize_ancillary_inputs({"IGBP": [archive]}, tmp_path / "local")

    def test_archive_that_is_not_a_zip_raises(self, tmp_path):
        archive = tmp_path / IGBP_ARCHIVE_NAME
        archive.write_bytes(b"not a zip")

        with pytest.raises(FmatchInputError, match="not a readable zip"):
            _materialize_ancillary_inputs({"IGBP": [archive]}, tmp_path / "local")

    def test_member_path_in_the_zip_is_not_used_for_the_unpacked_file(self, tmp_path, igbp_tile):
        tile_name, tile_bytes = igbp_tile
        archive = _write_zip(tmp_path / IGBP_ARCHIVE_NAME, {f"../../{tile_name}": tile_bytes})
        local_dir = tmp_path / "local"

        local = _materialize_ancillary_inputs({"IGBP": [archive]}, local_dir)

        assert local == {"IGBP": [local_dir / "IGBP" / tile_name]}
        assert not (tmp_path / tile_name).exists()


class TestManifestFilesByProductId:
    """Every file in the manifest is sorted by the product its name parses to; a name that does not parse stops the
    run rather than vanishing."""

    @staticmethod
    def _manifest(*files) -> Manifest:
        return Manifest(manifest_type=ManifestType.INPUT, files=[str(path) for path in files])

    def test_groups_libera_and_ancillary_files_by_product(self, l1b_radiometer_file_factory):
        l1b_file = l1b_radiometer_file_factory()
        nise = [f"s3://bucket/NISE_AMSR2_2026061{day}.HDFEOS" for day in (1, 0)]
        igbp = f"s3://bucket/{FMATCH_STAGED_GRANULE_NAMES[DataProductIdentifier.anc_modis_igbp]}"

        grouped = manifest_files_by_product_id(self._manifest(nise[0], l1b_file, igbp, nise[1]))

        assert grouped == {
            DataProductIdentifier.anc_nsidc_ice_snow: nise,
            DataProductIdentifier.l1b_rad: [str(l1b_file)],
            DataProductIdentifier.anc_modis_igbp: [igbp],
        }

    @pytest.mark.parametrize("name", [REAL_CF_CAM_FILE, "era5_single_levels_20250101T00.nc", "notes.txt"])
    def test_name_that_does_not_parse_raises(self, name):
        with pytest.raises(FmatchInputError, match=f"lists {re.escape(name)}, whose name does not parse"):
            manifest_files_by_product_id(self._manifest(f"s3://bucket/{name}"))

    def test_loose_igbp_tile_raises_naming_its_archive(self):
        with pytest.raises(FmatchInputError, match="ingested only inside its version archive"):
            manifest_files_by_product_id(self._manifest(f"s3://bucket/{FMATCH_STAGED_IGBP_TILE_NAME}"))

    def test_file_that_is_not_a_data_product_raises(self):
        name = "LIBERA_INPUT_MANIFEST_01J0000000000000000000000A.json"
        with pytest.raises(FmatchInputError, match="a ManifestFilename, which is not a data product"):
            manifest_files_by_product_id(self._manifest(f"s3://bucket/{name}"))


class TestRunAlgorithm:
    """The manifest-driven runner: its failure paths and one product per input for every variant."""

    @pytest.fixture
    def dropbox(self, tmp_path, monkeypatch):
        path = tmp_path / "dropbox"
        path.mkdir()
        monkeypatch.setenv("PROCESSING_PATH", str(path))
        return path

    def test_raises_without_processing_path(
        self, monkeypatch, generate_input_manifest_local, l1b_radiometer_file_factory
    ):
        monkeypatch.delenv("PROCESSING_PATH", raising=False)
        manifest_path = generate_input_manifest_local(
            l1b_radiometer_file_factory(), configuration=_step_configuration(CAM)
        )

        with pytest.raises(ValueError, match="PROCESSING_PATH"):
            run_algorithm(manifest_path)

    @pytest.mark.usefixtures("dropbox")
    def test_raises_without_processing_step(self, generate_input_manifest_local, l1b_radiometer_file_factory):
        manifest_path = generate_input_manifest_local(l1b_radiometer_file_factory())

        with pytest.raises(ValueError, match="No FMATCH processing step"):
            run_algorithm(manifest_path)

    @pytest.mark.usefixtures("dropbox")
    def test_raises_without_ancillary_inputs(self, generate_input_manifest_local, l1b_radiometer_file_factory):
        manifest_path = generate_input_manifest_local(
            l1b_radiometer_file_factory(), configuration=_step_configuration(CAM)
        )

        with pytest.raises(FmatchInputError, match="lists no granule of"):
            run_algorithm(manifest_path)

    @pytest.mark.usefixtures("dropbox")
    def test_raises_when_manifest_has_no_input(self, ancillary_manifest, cf_cam_camtime_file_factory):
        manifest_path = ancillary_manifest(IMAGER, cf_cam_camtime_file_factory())

        with pytest.raises(FmatchInputError, match="lists no RAD-4CH file"):
            run_algorithm(manifest_path)

    @pytest.mark.usefixtures("dropbox")
    def test_cam_raises_when_manifest_has_no_cf_cam(self, ancillary_manifest, l1b_radiometer_file_factory):
        manifest_path = ancillary_manifest(CAM, l1b_radiometer_file_factory())

        with pytest.raises(FmatchInputError, match="lists no CF-CAM product"):
            run_algorithm(manifest_path)

    @pytest.mark.usefixtures("fake_aggregation")
    @pytest.mark.parametrize("step", [CAM, IMAGER])
    def test_writes_one_product_per_input(
        self, dropbox, step, ancillary_manifest, l1b_radiometer_file_factory, cf_cam_file_factory
    ):
        config = RUNNER_CONFIGS[step]
        input_file = l1b_radiometer_file_factory()
        manifest_files = [input_file]
        if config.cloud_fraction_product_id is not None:
            with xr.open_dataset(input_file) as l1b:
                manifest_files.append(cf_cam_file_factory(l1b["radiometer_time"].values))
        manifest_path = ancillary_manifest(step, *manifest_files)

        output_manifest = Manifest.from_file(run_algorithm(manifest_path))

        assert output_manifest.manifest_type == ManifestType.OUTPUT
        assert len(output_manifest.files) == 1
        product_path = Path(str(output_manifest.files[0]))
        assert product_path.parent == dropbox
        assert LiberaDataProductFilename.from_file_path(product_path).data_product_id.value == config.mode.value
        with xr.open_dataset(product_path) as written:
            granules = written.attrs["InputGranules"].split(",")
        assert granules[: len(manifest_files)] == [path.name for path in manifest_files]
        # The ancillary granules follow under their manifest names, IGBP's version archive rather than its tile.
        assert granules[len(manifest_files) :] == [
            FMATCH_STAGED_GRANULE_NAMES[ReaderRegistry.get(reader_key).PRODUCT_ID]
            for reader_key in sorted(ReaderRegistry.get_readers_for_mode(config.mode))
        ]

    @pytest.mark.usefixtures("fake_aggregation", "dropbox")
    def test_cam_writes_cf_cam_cloud_fraction_matched_by_time(
        self, ancillary_manifest, l1b_radiometer_file_factory, cf_cam_file_factory
    ):
        input_file = l1b_radiometer_file_factory(n_footprints=8)
        with xr.open_dataset(input_file) as l1b:
            times = l1b["radiometer_time"].values
        # CF-CAM covers only some footprints, listed out of time order, and writes one as fill.
        cf_cam_file = cf_cam_file_factory(times[[5, 1, 2]], np.array([0.5, 0.25, np.nan]))
        manifest_path = ancillary_manifest(CAM, input_file, cf_cam_file)

        output_manifest = Manifest.from_file(run_algorithm(manifest_path))

        with xr.open_dataset(Path(str(output_manifest.files[0]))) as written:
            cloud_fraction = written["Cloud_Fraction_Camera"].values
        expected = np.full(8, np.nan, dtype=np.float32)
        expected[[1, 5]] = [25.0, 50.0]
        np.testing.assert_array_equal(cloud_fraction, expected)

    @pytest.mark.usefixtures("fake_aggregation", "dropbox")
    def test_cam_ignores_a_cf_cam_row_at_a_dropped_footprint(
        self, ancillary_manifest, l1b_radiometer_file_factory, cf_cam_file_factory
    ):
        input_file = l1b_radiometer_file_factory(n_footprints=8, n_invalid=2)
        with xr.open_dataset(input_file) as l1b:
            times = l1b["radiometer_time"].values
        # CF-CAM has a value at the first footprint, which the L1B read drops for its non-finite geolocation.
        cf_cam_file = cf_cam_file_factory(times[[0, 3]], np.array([0.75, 0.25]))
        manifest_path = ancillary_manifest(CAM, input_file, cf_cam_file)

        output_manifest = Manifest.from_file(run_algorithm(manifest_path))

        with xr.open_dataset(Path(str(output_manifest.files[0]))) as written:
            cloud_fraction = written["Cloud_Fraction_Camera"].values
        expected = np.full(6, np.nan, dtype=np.float32)
        expected[1] = 25.0
        np.testing.assert_array_equal(cloud_fraction, expected)

    @pytest.mark.usefixtures("fake_aggregation", "dropbox")
    def test_input_manifest_is_logged_as_structured_data(
        self, monkeypatch, caplog, ancillary_manifest, l1b_radiometer_file_factory
    ):
        input_file = l1b_radiometer_file_factory()
        manifest_path = ancillary_manifest(IMAGER, input_file)

        # Task logging replaces the root handlers, which would drop caplog's.
        monkeypatch.setattr(footprint_match_algorithm, "configure_task_logging", lambda task_id: None)
        with caplog.at_level(logging.INFO, logger=footprint_match_algorithm.__name__):
            run_algorithm(manifest_path)

        manifest_records = [
            record.msg
            for record in caplog.records
            if isinstance(record.msg, dict) and record.msg["msg"] == "Step 1: Read the input manifest"
        ]
        assert manifest_records[0]["manifest"]["files"][0] == str(input_file)


def _hours(n: float) -> np.timedelta64:
    return np.timedelta64(int(n * 3600), "s").astype("timedelta64[ns]")


# Every reader that checks its granules' dates, by the key of its real granule in fmatch_real_ancillary_granules.
_WINDOWED_READERS = [
    "CERES_SSF",
    "CLDPIX",
    "ERA5_Pressure",
    "ERA5_Surface",
    "NISE",
    "VIIRS_AOD",
]


class TestCheckAncillaryGranuleDates:
    """A granule dated more than its reader's window from the footprints' UTC days is rejected before aggregation.

    The real NISE granule covers 2026-06-11 (00:00 to 00:00 the next day). Every reader of a daily or hourly product
    reads the day before and after the footprints' day too, so it accepts every granule of those days, whatever part
    of its day the input covers, and rejects one farther away. The NISE reader's window is shifted a day later, since
    a NISE file's newest data are a day before its date: it accepts the files dated from the footprints' day to two
    days after it.
    """

    @pytest.fixture
    def nise(self, fmatch_real_ancillary_granules):
        return {"NISE": [fmatch_real_ancillary_granules["NISE"]]}

    @staticmethod
    def _day(date: str) -> np.ndarray:
        """Footprint times spanning 03:00 to 21:00 UTC of ``date``."""
        return np.array([f"{date}T03:00:00", f"{date}T12:00:00", f"{date}T21:00:00"], dtype="datetime64[ns]")

    @pytest.mark.parametrize("reader_key", _WINDOWED_READERS)
    def test_granule_covering_the_footprints_passes(self, fmatch_real_ancillary_granules, reader_key):
        path = fmatch_real_ancillary_granules[reader_key]
        start, end = ReaderRegistry.get(reader_key).granule_span(path)
        check_ancillary_granule_dates({reader_key: [path]}, np.array([start + (end - start) // 2]))

    @pytest.mark.parametrize("reader_key", ["NISE", "VIIRS_AOD"])
    def test_daily_grid_readers_accept_the_neighbouring_days(self, reader_key):
        """The NISE and VIIRS AOD readers declare a granule date window of one day.

        Both products are daily global grids, and a run stages three days of each so that a footprint near midnight can
        be matched to the neighbouring day's observation. The window is how far from the footprint times a granule's
        date may lie before the run is stopped with an input error. With a window of zero the date check would refuse
        the neighbouring days' files, and every run that staged them would fail.

        Reads ``GRANULE_DATE_WINDOW`` from each of the two reader classes in the registry and asserts it is one day.
        """
        assert ReaderRegistry.get(reader_key).GRANULE_DATE_WINDOW == np.timedelta64(1, "D")

    @pytest.mark.parametrize("reader_key", _WINDOWED_READERS)
    def test_only_nise_shifts_its_window(self, reader_key):
        """Only the NISE reader moves its granule date window later, by one day; every other reader's shift is zero.

        A NISE file holds observations from before the date in its name, the newest a day before, so the files useful
        for footprints on day D are those dated D, D+1 and D+2. ``GRANULE_DATE_SHIFT`` moves the accepted dates later
        to match. Without it on NISE the D+2 file would be refused; with it on any other reader, that reader would
        accept a file from two days after the footprints and refuse the one from the day before.

        Reads ``GRANULE_DATE_SHIFT`` from every reader that checks its granules' dates and asserts one day for NISE
        and zero days for each of the others.
        """
        expected = np.timedelta64(1, "D") if reader_key == "NISE" else np.timedelta64(0, "D")
        assert ReaderRegistry.get(reader_key).GRANULE_DATE_SHIFT == expected

    def test_same_day_granule_passes(self, nise):
        """The NISE granule of 2026-06-11 is accepted for footprints on 2026-06-11."""
        check_ancillary_granule_dates(nise, self._day("2026-06-11"))

    @pytest.mark.parametrize("date", ["2026-06-09", "2026-06-10"])
    def test_granule_dated_one_or_two_days_after_the_footprints_passes(self, nise, date):
        """``check_ancillary_granule_dates`` accepts a NISE file dated one or two days after the footprints' UTC day.

        A NISE file holds data from before its own date, so the file dated a day after the footprints holds the
        footprints' own day, and the observation made the day after them reaches a run only through the file dated two
        days after. If the check refused these files, a run that listed them would fail, and a run that left them out
        would match footprints to snow and ice observed on an earlier day than the nearest one available.

        Checks the real NISE granule of 2026-06-11 against footprints at 03:00, 12:00 and 21:00 UTC on 2026-06-10 and
        on 2026-06-09, which make it the D+1 and the D+2 file; neither call may raise.
        """
        check_ancillary_granule_dates(nise, self._day(date))

    @pytest.mark.parametrize("date", ["2026-06-08", "2026-06-12"])
    def test_granule_of_another_day_raises(self, nise, fmatch_real_ancillary_granules, date):
        """``check_ancillary_granule_dates`` rejects a NISE file dated a day before the footprints' day or three after.

        A file from the wrong day would otherwise be used without complaint, and the product would report snow and ice
        observed at some other time. The person who staged the file needs the error to say which file is wrong, when
        the footprints were, and why the dates NISE accepts run later than other products'.

        Checks the real NISE granule of 2026-06-11 against footprints at 03:00, 12:00 and 21:00 UTC on 2026-06-12 (the
        file is D-1) and on 2026-06-08 (the file is D+3). Each must raise ``FmatchInputError`` whose message names the
        file and the start of the span it covers, gives the footprint time range, and says the window is shifted 24
        hours later because NISE granules hold data from before their own dates.
        """
        with pytest.raises(FmatchInputError, match="outside their reader's window") as excinfo:
            check_ancillary_granule_dates(nise, self._day(date))
        message = str(excinfo.value)
        assert f"NISE: {fmatch_real_ancillary_granules['NISE'].name} covers 2026-06-11T00:00:00Z" in message
        assert f"footprint times, {date}T03:00:00Z to {date}T21:00:00Z" in message
        assert "shifted 24 hours later: NISE granules hold data from before their own dates" in message

    @staticmethod
    def _first_rejecting_footprints(
        reader_key: str, path: Path, granule_is: str
    ) -> tuple[np.datetime64, np.datetime64]:
        """The footprint day nearest the granule whose window excludes it, and the day just inside, each at 01:00.

        A granule older than the footprints is rejected once the footprints' first day starts at or after its end
        plus the window less the shift; a newer one once their last day ends at or before its start minus the window
        and the shift.
        """
        reader = ReaderRegistry.get(reader_key)
        start, end = reader.granule_span(path)
        one_day = np.timedelta64(1, "D")
        if granule_is == "older":
            edge = end + reader.GRANULE_DATE_WINDOW - reader.GRANULE_DATE_SHIFT
            rejecting_day = edge.astype("datetime64[D]").astype("datetime64[ns]")
            if rejecting_day < edge:
                rejecting_day += one_day
            accepting_day = rejecting_day - one_day
        else:
            accepting_day = (
                (start - reader.GRANULE_DATE_WINDOW - reader.GRANULE_DATE_SHIFT)
                .astype("datetime64[D]")
                .astype("datetime64[ns]")
            )
            rejecting_day = accepting_day - one_day
        return rejecting_day + _hours(1), accepting_day + _hours(1)

    @pytest.mark.parametrize("reader_key", _WINDOWED_READERS)
    @pytest.mark.parametrize("granule_is", ["older", "newer"])
    def test_every_reader_rejects_a_granule_beyond_its_window_of_the_footprint_days(
        self, fmatch_real_ancillary_granules, reader_key, granule_is
    ):
        """Every reader's granule is rejected for a footprint on the nearest UTC day whose date window misses it.

        The date window is what stops a run that was given a file from the wrong day. If an edge sat farther out than
        the reader declares, such a file would be matched to the footprints and the product would hold values observed
        at another time. Together with the acceptance test beside it, this pins the day on which each edge of each
        reader's window lies, including both edges of NISE's window, which is moved a day later.

        For each reader's real granule, on each side, ``_first_rejecting_footprints`` works out, from the granule's
        span and the reader's ``GRANULE_DATE_WINDOW`` and ``GRANULE_DATE_SHIFT``, the UTC day nearest the granule
        whose window does not reach it. Passes one footprint at 01:00 on that day and asserts ``FmatchInputError``
        naming the reader and the file.
        """
        path = fmatch_real_ancillary_granules[reader_key]
        rejecting, _ = self._first_rejecting_footprints(reader_key, path, granule_is)

        with pytest.raises(FmatchInputError, match=f"{reader_key}: {path.name} covers"):
            check_ancillary_granule_dates({reader_key: [path]}, np.array([rejecting]))

    @pytest.mark.parametrize("reader_key", _WINDOWED_READERS)
    @pytest.mark.parametrize("granule_is", ["older", "newer"])
    def test_every_reader_accepts_a_granule_on_the_last_day_its_window_reaches(
        self, fmatch_real_ancillary_granules, reader_key, granule_is
    ):
        """Every reader's granule is accepted for a footprint on the farthest UTC day whose date window reaches it.

        A check that refused a granule within the declared window would stop runs whose inputs are right: the
        neighbouring days' files are staged on purpose, so that a footprint near midnight can take the nearer
        observation.

        For each reader's real granule, on each side, takes from ``_first_rejecting_footprints`` the UTC day one
        nearer the granule than the nearest day that rejects it, passes one footprint at 01:00 on that day, and
        asserts the check does not raise.
        """
        path = fmatch_real_ancillary_granules[reader_key]
        _, accepting = self._first_rejecting_footprints(reader_key, path, granule_is)

        check_ancillary_granule_dates({reader_key: [path]}, np.array([accepting]))

    @pytest.fixture
    def cldpix_on(self, tmp_path, fmatch_real_ancillary_granules, cldpix_on_day_file_factory):
        """Factory copying the real CLDPIX granule (its 15:00 UTC hour) onto a day, returning the reader's staging."""

        def _on(day: str) -> dict[str, list[Path]]:
            destination = tmp_path / f"CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.{day.replace('-', '')}15.nc"
            cldpix_on_day_file_factory(fmatch_real_ancillary_granules["CLDPIX"], destination, np.datetime64(day))
            return {"CLDPIX": [destination]}

        return _on

    # Footprints in the first fifth of a second of 2026-06-11, as a partial-day L1B granule's.
    _PARTIAL_DAY = np.array(["2026-06-11T00:00:00", "2026-06-11T00:00:00.2"], dtype="datetime64[ns]")

    @pytest.mark.parametrize("day", ["2026-06-10", "2026-06-12"])
    def test_partial_day_input_accepts_every_hour_of_the_neighbouring_days(self, cldpix_on, day):
        """An input covering a fraction of a second of its day accepts an afternoon granule of either neighbouring day.

        A manifest lists every granule of the day before and the day after the footprints' day, whatever part of that
        day the Libera input covers. If the window were measured from the footprint times themselves, an input at the
        start of its day would refuse the next day's granules that begin more than a day after its last footprint, and
        the run would fail on inputs that are right.

        Copies the real CLDPIX granule's 15:00 UTC hour onto 2026-06-10 and onto 2026-06-12 and checks each against
        two footprints in the first fifth of a second of 2026-06-11; neither call may raise. The copy on 2026-06-12
        begins 39 hours after the footprints, so it is the one that needs the window measured from the whole day.
        """
        check_ancillary_granule_dates(cldpix_on(day), self._PARTIAL_DAY)

    @pytest.mark.parametrize("day", ["2026-06-09", "2026-06-13"])
    def test_partial_day_input_rejects_the_days_beyond_the_neighbours(self, cldpix_on, day):
        """An input covering a fraction of a second of its day rejects a granule two days before or after that day.

        Measuring the window from whole days must not widen it past the neighbouring days. A granule two days from the
        footprints' day is outside the one-day window of a reader with no shift, such as CLDPIX's, and if the check
        accepted it, its values would be applied to footprints of the wrong day.

        Copies the real CLDPIX granule's 15:00 UTC hour onto 2026-06-09 and onto 2026-06-13 and checks each against
        two footprints in the first fifth of a second of 2026-06-11; each must raise ``FmatchInputError`` naming the
        CLDPIX reader and its file.
        """
        with pytest.raises(FmatchInputError, match="CLDPIX: CER_CLDPIX"):
            check_ancillary_granule_dates(cldpix_on(day), self._PARTIAL_DAY)

    def test_input_crossing_midnight_widens_the_window_by_its_second_day(self, cldpix_on):
        """An input whose footprints cross midnight is checked against both of its UTC days, with one day after them.

        A footprint on the second day can take the nearest observation from the day after it, as a footprint of a
        single-day input can, so that day's granules must be accepted, or the run would fail on a manifest that lists
        them. The day after that is at least two days from every footprint's day and must be rejected, or its values
        would be applied to the wrong day.

        Checks copies of the real CLDPIX granule's 15:00 UTC hour against two footprints, one second before and one
        second after the midnight between 2026-06-11 and 2026-06-12: the copy on 2026-06-13 must not raise, and the
        copy on 2026-06-14 must raise ``FmatchInputError`` naming the CLDPIX reader and its file. Only the later edge
        of the window is checked.
        """
        crossing = np.array(["2026-06-11T23:59:59", "2026-06-12T00:00:01"], dtype="datetime64[ns]")
        check_ancillary_granule_dates(cldpix_on("2026-06-13"), crossing)
        with pytest.raises(FmatchInputError, match="CLDPIX: CER_CLDPIX"):
            check_ancillary_granule_dates(cldpix_on("2026-06-14"), crossing)

    def test_message_names_every_granule_outside_its_window(self, fmatch_real_ancillary_granules, cldpix_on):
        """The error from ``check_ancillary_granule_dates`` lists every granule outside its window, and only those.

        A person fixing a manifest needs all the wrong files named at once, each with the range of days its reader
        accepts, or they would fix one file, run again and meet the next. A file that is acceptable must not be listed,
        or they would replace a good file.

        Checks the real NISE and VIIRS AOD granules of 2026-06-11 and a copy of the real CLDPIX granule's 15:00 UTC
        hour on 2026-06-14 against one footprint at 12:00 on 2026-06-12. The message must count two granules: the
        CLDPIX file, with the start of its span, the range it had to overlap (2026-06-11 00:00 to 2026-06-14 00:00)
        and its window of 24 hours either side; and the NISE file, with the note that its window is shifted 24 hours
        later. It must give the footprint time, must not mention VIIRS AOD, whose granule is inside its window, and
        must say what to list in the manifest instead.
        """
        granules = {key: [fmatch_real_ancillary_granules[key]] for key in ("NISE", "VIIRS_AOD")} | cldpix_on(
            "2026-06-14"
        )

        # Footprints on 2026-06-12 accept CLDPIX and VIIRS_AOD granules overlapping 2026-06-11 to 2026-06-14, and NISE
        # granules overlapping 2026-06-12 to 2026-06-15: the VIIRS_AOD granule of 2026-06-11 is inside, the CLDPIX
        # granule of 2026-06-14 15:00 is beyond, and the NISE granule of 2026-06-11 is the file of the day before.
        with pytest.raises(FmatchInputError, match="^2 ancillary granule") as excinfo:
            check_ancillary_granule_dates(granules, np.array(["2026-06-12T12:00:00"], dtype="datetime64[ns]"))
        message = str(excinfo.value)
        assert "CLDPIX: CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.2026061415.nc covers 2026-06-14T15" in message
        assert "must overlap 2026-06-11T00:00:00Z to 2026-06-14T00:00:00Z" in message
        assert "(window 24 hours either side)" in message
        assert "around the UTC days of the Libera input's footprint times, 2026-06-12T12:00:00Z" in message
        assert f"NISE: {fmatch_real_ancillary_granules['NISE'].name}" in message
        assert "shifted 24 hours later: NISE granules hold data from before their own dates" in message
        assert "VIIRS_AOD:" not in message
        assert "List in the input manifest's files, instead of these, granules that overlap" in message

    @pytest.mark.parametrize("date", ["2010-01-01", "2026-06-11", "2040-12-31"])
    def test_igbp_granule_of_any_year_passes(self, fmatch_real_ancillary_granules, date):
        """IGBP's annual map (here 2025) is applied to later dates, so its date is never checked."""
        check_ancillary_granule_dates({"IGBP": [fmatch_real_ancillary_granules["IGBP"]]}, self._day(date))

    def test_reader_without_a_window_is_not_read(self, tmp_path):
        """A reader whose GRANULE_DATE_WINDOW is None is skipped without reading its granule's span."""
        empty = tmp_path / "unreadable.nc"
        empty.touch()
        assert ReaderRegistry.get("_fake_agg_mean").GRANULE_DATE_WINDOW is None

        check_ancillary_granule_dates({"_fake_agg_mean": [empty]}, self._day("2026-06-11"))

    @pytest.mark.parametrize(
        "footprint_time",
        [np.array([], dtype="datetime64[ns]"), np.array(["NaT", "NaT"], dtype="datetime64[ns]")],
        ids=["empty", "all-NaT"],
    )
    def test_no_valid_footprint_time_checks_nothing(self, nise, footprint_time):
        """With no valid footprint time there is nothing to date a granule against, so no granule is rejected.

        The same granule is rejected once a footprint time on another day is present.
        """
        check_ancillary_granule_dates(nise, footprint_time)
        with pytest.raises(FmatchInputError, match="outside their reader's window"):
            check_ancillary_granule_dates(nise, np.concatenate([footprint_time, self._day("2026-06-13")]))

    def test_nat_footprint_times_are_ignored(self, nise):
        times = np.concatenate([self._day("2026-06-11"), np.array(["NaT"], dtype="datetime64[ns]")])
        check_ancillary_granule_dates(nise, times)

        with pytest.raises(FmatchInputError, match="NISE"):
            check_ancillary_granule_dates(nise, np.concatenate([self._day("2026-06-13"), times[-1:]]))

    def test_unreadable_granule_metadata_raises(self, tmp_path):
        granule = tmp_path / "AERDB_D3_no_coverage.nc"
        with netCDF4.Dataset(granule, "w"):
            pass

        with pytest.raises(ValueError, match="time_coverage_start"):
            check_ancillary_granule_dates({"VIIRS_AOD": [granule]}, self._day("2026-06-11"))

    @pytest.mark.usefixtures("fake_aggregation")
    @pytest.mark.parametrize("step", [CAM, IMAGER_CAMTIME])
    def test_run_checks_the_input_footprint_times(
        self,
        tmp_path,
        monkeypatch,
        step,
        l1b_radiometer_file_factory,
        cf_cam_file_factory,
        cf_cam_camtime_file_factory,
        stage_fmatch_ancillary_granules,
    ):
        """``create_and_write_data_product`` checks the granules against the radiometer times of an L1B input, or the
        pseudo-footprints' camera times of a CF-CAM-CAMTIME input, before writing the product."""
        config = RUNNER_CONFIGS[step]
        cloud_fraction = None
        if config.is_camera_timescale:
            input_file = cf_cam_camtime_file_factory(n_images=2)
            with xr.open_dataset(input_file) as camtime:
                expected_times = np.unique(camtime["CAMERA_TIME"].values)
        else:
            input_file = l1b_radiometer_file_factory()
            expected_times = load_l1b_radiometer_inputs(input_file)["RADIOMETER_TIME"]
            cloud_fraction = load_cf_cam_cloud_fraction([cf_cam_file_factory(expected_times)])
        staged = stage_fmatch_ancillary_granules(tmp_path / "ancillary", config.mode, empty=True)
        ancillary_inputs = ancillary_inputs_by_reader(
            {product_id: [str(path)] for product_id, path in staged.items()}, config.mode
        )
        checked = {}

        def reject(source_file_paths, footprint_time):
            checked.update(source_file_paths=source_file_paths, footprint_time=footprint_time)
            raise FmatchInputError("dated outside")

        monkeypatch.setattr(footprint_match_algorithm, "check_ancillary_granule_dates", reject)
        monkeypatch.setattr(footprint_match_algorithm, "write_fmatch_product", pytest.fail)

        with pytest.raises(FmatchInputError, match="dated outside"):
            create_and_write_data_product(
                input_file,
                tmp_path,
                config,
                ancillary_inputs,
                cloud_fraction=cloud_fraction,
                ancillary_granule_names=[path.name for path in staged.values()],
            )
        assert checked["source_file_paths"] == ancillary_inputs
        np.testing.assert_array_equal(np.unique(checked["footprint_time"]), expected_times)


class TestLiberaInputsFromS3:
    """Libera inputs in S3 are read through smart_open, with no local copy made by the runner."""

    def test_l1b_input_reads_from_s3(self, l1b_radiometer_file_factory, create_mock_bucket, write_file_to_s3):
        l1b_file = l1b_radiometer_file_factory(n_footprints=8)
        bucket = create_mock_bucket()
        s3_l1b = write_file_to_s3(l1b_file, S3Path(f"s3://{bucket.name}/l1b/{l1b_file.name}"))

        np.testing.assert_array_equal(
            load_l1b_radiometer_inputs(s3_l1b)["RADIOMETER_TIME"],
            load_l1b_radiometer_inputs(l1b_file)["RADIOMETER_TIME"],
        )

    def test_cf_cam_input_reads_from_s3(self, cf_cam_file_factory, create_mock_bucket, write_file_to_s3):
        times = np.datetime64("2026-06-11T00:00:00", "ns") + np.arange(3) * np.timedelta64(10, "ms")
        cf_cam_file = cf_cam_file_factory(times, np.array([0.0, 0.25, 0.5]))
        bucket = create_mock_bucket()
        s3_cf_cam = write_file_to_s3(cf_cam_file, S3Path(f"s3://{bucket.name}/cf/{cf_cam_file.name}"))

        cloud_fraction = load_cf_cam_cloud_fraction([s3_cf_cam])

        np.testing.assert_array_equal(cloud_fraction.radiometer_time, times)
        np.testing.assert_array_equal(cloud_fraction.cloud_fraction, [0.0, 25.0, 50.0])


class TestLoadCfCamCloudFraction:
    """CF-CAM is read once per run, sorted by radiometer time, and must carry cam_cloud_fraction with its units."""

    TIMES = np.datetime64("2026-06-11T00:00:00", "ns") + np.arange(6) * np.timedelta64(10, "ms")

    def test_no_files_raises(self):
        with pytest.raises(FmatchInputError, match="lists no CF-CAM product"):
            load_cf_cam_cloud_fraction([])

    def test_file_without_cloud_fraction_raises(self, cf_cam_file_factory):
        cf_cam_file = cf_cam_file_factory(self.TIMES, cloud_fraction_variable="Cloud_Fraction")

        with pytest.raises(FmatchInputError, match="no cam_cloud_fraction variable"):
            load_cf_cam_cloud_fraction([cf_cam_file])

    def test_fraction_is_converted_to_percent(self, cf_cam_file_factory):
        fraction = np.array([0.0, 0.25, 0.5, 0.75, 1.0, np.nan], dtype=np.float32)
        cf_cam_file = cf_cam_file_factory(self.TIMES, fraction, units="1")

        values = load_cf_cam_cloud_fraction([cf_cam_file]).cloud_fraction

        np.testing.assert_array_equal(values, np.array([0.0, 25.0, 50.0, 75.0, 100.0, np.nan], dtype=np.float32))
        assert values.dtype == np.float32

    @pytest.mark.parametrize("units", [None, "percent", "fraction", "%"])
    def test_missing_or_unknown_units_raise(self, cf_cam_file_factory, units):
        cf_cam_file = cf_cam_file_factory(self.TIMES, units=units)

        with pytest.raises(FmatchInputError, match=rf"states units {units!r} for cam_cloud_fraction"):
            load_cf_cam_cloud_fraction([cf_cam_file])

    def test_files_are_combined_in_time_order_with_fill_as_nan(self, tmp_path, cf_cam_file_factory):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        late = cf_cam_file_factory(self.TIMES[3:], np.array([0.375, np.nan, 0.625]), directory=tmp_path / "a")
        early = cf_cam_file_factory(self.TIMES[:3], np.array([0.0, 0.125, 0.25]), directory=tmp_path / "b")

        cloud_fraction = load_cf_cam_cloud_fraction([late, early])

        np.testing.assert_array_equal(cloud_fraction.radiometer_time, self.TIMES)
        np.testing.assert_array_equal(
            cloud_fraction.cloud_fraction, np.array([0.0, 12.5, 25.0, 37.5, np.nan, 62.5], dtype=np.float32)
        )
        assert cloud_fraction.file_names == (late.name, early.name)

    def test_duplicate_times_across_files_raise(self, tmp_path, cf_cam_file_factory):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        first = cf_cam_file_factory(self.TIMES[:4], directory=tmp_path / "a")
        second = cf_cam_file_factory(self.TIMES[3:], directory=tmp_path / "b")

        with pytest.raises(CloudFractionTimeMismatchError, match="appear more than once"):
            load_cf_cam_cloud_fraction([first, second])


class TestRadiometerCloudFractionValuesFor:
    """CF-CAM rows match L1B footprints by exact radiometer time, and a misaligned input stops the run."""

    FOOTPRINTS = np.datetime64("2026-06-11T00:00:00", "ns") + np.arange(5) * np.timedelta64(10, "ms")

    @staticmethod
    def _cloud_fraction(times, values) -> RadiometerCloudFraction:
        return RadiometerCloudFraction(
            radiometer_time=np.asarray(times, dtype="datetime64[ns]"),
            cloud_fraction=np.asarray(values, dtype=np.float32),
            file_names=("cf.nc",),
        )

    def test_unmatched_footprints_are_nan_and_rows_outside_the_granule_are_ignored(self):
        before = self.FOOTPRINTS[0] - np.timedelta64(1, "s")
        after = self.FOOTPRINTS[-1] + np.timedelta64(1, "s")
        cloud_fraction = self._cloud_fraction(
            [before, self.FOOTPRINTS[1], self.FOOTPRINTS[3], after], [99.0, 10.0, 30.0, 99.0]
        )

        values = cloud_fraction.values_for(self.FOOTPRINTS, granule_time=self.FOOTPRINTS)

        np.testing.assert_array_equal(values, np.array([np.nan, 10.0, np.nan, 30.0, np.nan], dtype=np.float32))

    def test_row_inside_the_granule_matching_no_footprint_raises(self):
        offset = self.FOOTPRINTS[2] + np.timedelta64(1, "us")
        cloud_fraction = self._cloud_fraction([self.FOOTPRINTS[1], offset], [10.0, 20.0])

        with pytest.raises(CloudFractionTimeMismatchError, match="match no L1B time"):
            cloud_fraction.values_for(self.FOOTPRINTS, granule_time=self.FOOTPRINTS)

    def test_fill_row_inside_the_granule_matching_no_footprint_is_ignored(self):
        offset = self.FOOTPRINTS[2] + np.timedelta64(1, "us")
        cloud_fraction = self._cloud_fraction([self.FOOTPRINTS[1], offset], [10.0, np.nan])

        values = cloud_fraction.values_for(self.FOOTPRINTS, granule_time=self.FOOTPRINTS)

        assert values[1] == 10.0
        assert np.isnan(np.delete(values, 1)).all()

    def test_row_at_a_dropped_footprint_is_ignored(self):
        # The L1B read dropped the footprint at FOOTPRINTS[2], so the product has no row for CF-CAM's value there.
        kept = np.delete(self.FOOTPRINTS, 2)
        cloud_fraction = self._cloud_fraction([self.FOOTPRINTS[1], self.FOOTPRINTS[2]], [10.0, 20.0])

        values = cloud_fraction.values_for(kept, granule_time=self.FOOTPRINTS)

        np.testing.assert_array_equal(values, np.array([np.nan, 10.0, np.nan, np.nan], dtype=np.float32))

    def test_rows_only_at_dropped_footprints_cover_the_granule(self):
        kept = np.delete(self.FOOTPRINTS, 2)
        cloud_fraction = self._cloud_fraction([self.FOOTPRINTS[2]], [20.0])

        values = cloud_fraction.values_for(kept, granule_time=self.FOOTPRINTS)

        assert np.isnan(values).all()

    @pytest.mark.parametrize("times", [[], [np.datetime64("2026-06-12T00:00:00", "ns")]])
    def test_no_footprint_matched_raises(self, times):
        cloud_fraction = self._cloud_fraction(times, [50.0] * len(times))

        with pytest.raises(CloudFractionTimeMismatchError, match="do not cover it"):
            cloud_fraction.values_for(self.FOOTPRINTS, granule_time=self.FOOTPRINTS)


class TestRealCfCamFile:
    """The CF-CAM read on a real CF-CAM granule's layout: its time encoding, fill values and variable names."""

    @pytest.fixture
    def real_cf_cam(self, fmatch_real_data_path) -> Path:
        return fmatch_real_data_path / REAL_CF_CAM_FILE

    @pytest.fixture
    def writable_cf_cam(self, real_cf_cam, tmp_path) -> Path:
        """A copy of the real granule a test can change."""
        return Path(shutil.copy(real_cf_cam, tmp_path / real_cf_cam.name))

    @staticmethod
    def _raw(path: Path, name: str) -> np.ndarray:
        """Read a variable's stored values, with no fill masking or time decoding."""
        with netCDF4.Dataset(path) as dataset:
            dataset.set_auto_maskandscale(False)
            return dataset[name][:]

    def test_times_decode_and_the_fraction_reads_as_percent(self, real_cf_cam):
        stored = self._raw(real_cf_cam, "radiometer_time")

        cloud_fraction = load_cf_cam_cloud_fraction([real_cf_cam])

        expected = np.datetime64("1958-01-01T00:00:00", "ns") + stored.astype("timedelta64[ns]")
        np.testing.assert_array_equal(cloud_fraction.radiometer_time, expected)
        # The granule states units "1", a fraction.
        np.testing.assert_array_equal(
            cloud_fraction.cloud_fraction, self._raw(real_cf_cam, "cam_cloud_fraction") * np.float32(100.0)
        )
        assert cloud_fraction.cloud_fraction.dtype == np.float32

    def test_fill_value_reads_as_nan(self, writable_cf_cam):
        fill = np.float32(-999.0)
        with netCDF4.Dataset(writable_cf_cam, "a") as dataset:
            dataset.set_auto_maskandscale(False)
            assert dataset["cam_cloud_fraction"].getncattr("_FillValue") == fill
            dataset["cam_cloud_fraction"][2] = fill

        values = load_cf_cam_cloud_fraction([writable_cf_cam]).cloud_fraction

        assert np.isnan(values[2])
        assert np.isfinite(np.delete(values, 2)).all()

    def test_rows_match_footprints_by_exact_time(self, real_cf_cam):
        cloud_fraction = load_cf_cam_cloud_fraction([real_cf_cam])
        cf_times = cloud_fraction.radiometer_time
        # L1B footprints at every CF-CAM time plus one 5 ms later, which CF-CAM does not cover.
        footprint_time = np.sort(np.concatenate([cf_times, cf_times + np.timedelta64(5, "ms")]))

        values = cloud_fraction.values_for(footprint_time, granule_time=footprint_time)

        covered = np.isin(footprint_time, cf_times)
        np.testing.assert_array_equal(values[covered], cloud_fraction.cloud_fraction)
        assert np.isnan(values[~covered]).all()

    def test_row_with_no_footprint_at_its_time_raises(self, real_cf_cam):
        cloud_fraction = load_cf_cam_cloud_fraction([real_cf_cam])

        granule_time = np.delete(cloud_fraction.radiometer_time, 6)

        with pytest.raises(CloudFractionTimeMismatchError, match="match no L1B time"):
            cloud_fraction.values_for(granule_time, granule_time=granule_time)


class TestCreateAndWriteCloudFractionInput:
    """The CF-CAM cloud fraction is required for FMATCH-CAM and refused for every other mode."""

    def test_cam_without_cloud_fraction_raises(self, tmp_path, l1b_radiometer_file_factory):
        with pytest.raises(ValueError, match="requires the CF-CAM cloud fraction"):
            create_and_write_data_product(
                l1b_radiometer_file_factory(), tmp_path, RUNNER_CONFIGS[CAM], {}, ancillary_granule_names=[]
            )

    def test_imager_with_cloud_fraction_raises(self, tmp_path, l1b_radiometer_file_factory, cf_cam_file_factory):
        l1b_file = l1b_radiometer_file_factory()
        times = load_l1b_radiometer_inputs(l1b_file)["RADIOMETER_TIME"]
        cloud_fraction = load_cf_cam_cloud_fraction([cf_cam_file_factory(times)])

        with pytest.raises(ValueError, match="takes no CF-CAM input"):
            create_and_write_data_product(
                l1b_file,
                tmp_path,
                RUNNER_CONFIGS[IMAGER],
                {},
                cloud_fraction=cloud_fraction,
                ancillary_granule_names=[],
            )
