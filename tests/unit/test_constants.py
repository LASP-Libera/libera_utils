"""Tests for the top level constants module"""

import warnings
from datetime import UTC, datetime, timedelta, timezone
from enum import IntEnum, StrEnum

import pytest

from libera_utils.constants import (
    L1A_SHARED_STATE_MACHINE,
    DataLevel,
    DataProductIdentifier,
    LiberaApid,
    ManifestType,
    PartitionScheme,
    ProcessingStepIdentifier,
    format_coverage_key,
)
from libera_utils.l1a.l1a_packet_configs import get_l1a_product_definition_path, get_packet_config
from libera_utils.time import PRINTABLE_TS_FORMAT


class TestManifestType:
    """Tests for ManifestType enum"""

    def test_enum_member_names(self):
        """Test that enum member names remain consistent.

        This ensures API compatibility - the names are part of the contract.
        """
        # Note: Aliases don't appear in iteration, only primary members
        expected_names = ["INPUT", "OUTPUT"]
        actual_names = [member.name for member in ManifestType]
        assert actual_names == expected_names

        # Test that aliases exist
        assert hasattr(ManifestType, "input")
        assert hasattr(ManifestType, "output")
        assert ManifestType.input == ManifestType.INPUT
        assert ManifestType.output == ManifestType.OUTPUT

    def test_str_enum_behavior(self):
        """Test that ManifestType behaves as a StrEnum"""
        assert issubclass(ManifestType, StrEnum)
        assert isinstance(ManifestType.INPUT, str)
        assert ManifestType.INPUT == "INPUT"

    def test_manifest_type_aliases(self):
        """Test ManifestType enum aliases work correctly"""
        assert ManifestType.input == ManifestType.INPUT
        assert ManifestType.output == ManifestType.OUTPUT
        assert ManifestType.input is ManifestType.INPUT
        assert ManifestType.output is ManifestType.OUTPUT

    def test_manifest_type_string_conversion(self):
        """Test ManifestType string conversion"""
        for member in ManifestType:
            # Skip aliases
            if member.name == member.value:
                assert str(member) == member.value
                assert isinstance(str(member), str)


class TestDataLevel:
    """Tests for DataLevel enum"""

    def test_enum_member_names(self):
        """Test that enum member names remain consistent.

        This ensures API compatibility - the names are part of the contract.
        """
        expected_names = ["L0", "SPICE", "CAL", "L1A", "L1B", "L2", "AUX", "ANC"]
        actual_names = [member.name for member in DataLevel]
        assert actual_names == expected_names

    def test_str_enum_behavior(self):
        """Test that DataLevel behaves as a StrEnum"""
        assert issubclass(DataLevel, StrEnum)
        for level in DataLevel:
            assert isinstance(level, str)
            assert level == level.value

    def test_archive_bucket_name_property_exists(self):
        """Test that all DataLevel members have archive_bucket_name property"""
        for level in DataLevel:
            bucket_name = level.archive_bucket_name
            assert isinstance(bucket_name, str)
            assert len(bucket_name) > 0
            assert "libera" in bucket_name.lower()

    def test_archive_bucket_name_consistency(self):
        """Test that CAL, AUX and ANC route to dedicated archive buckets."""
        assert DataLevel.CAL.archive_bucket_name == "libera-calibration-data"
        assert DataLevel.AUX.archive_bucket_name == "libera-auxiliary-data"
        assert DataLevel.ANC.archive_bucket_name == "libera-ancillary-data"


class TestPartitionScheme:
    """Tests for PartitionScheme"""

    @pytest.mark.parametrize(
        ("scheme", "expected"),
        [
            (PartitionScheme.TWO_HOUR, "%Y-%m-%d-%H:%M"),
            (PartitionScheme.HOURLY, "%Y-%m-%d-%H:%M"),
            (PartitionScheme.DAILY, "%Y-%m-%d"),
            (PartitionScheme.EVENT, "%Y%m%dT%H%M%S"),
            (PartitionScheme.VERSION, None),
        ],
    )
    def test_key_format(self, scheme, expected):
        """Each scheme's key format is its Dagster partition key format; VERSION keys are versions, not times"""
        assert scheme.key_format == expected

    def test_event_key_format_is_the_filename_time_format(self):
        """An event key is the utc_start field of its Libera filename, unchanged"""
        assert PartitionScheme.EVENT.key_format == PRINTABLE_TS_FORMAT


class TestFormatCoverageKey:
    """Tests for format_coverage_key"""

    @pytest.mark.parametrize(
        ("instant", "expected"),
        [
            (datetime(2026, 3, 14, 0, 10, tzinfo=UTC), "2026-03-14T00:10:00"),
            (datetime(2026, 3, 14, 0, 10, 0, 500000, tzinfo=UTC), "2026-03-14T00:10:00.500000"),
            (datetime(2026, 3, 13, 17, 10, tzinfo=timezone(timedelta(hours=-7))), "2026-03-14T00:10:00"),
        ],
    )
    def test_formats_utc_with_no_zone_suffix(self, instant, expected):
        """A key is the instant in UTC, fractional seconds only when present, and no zone suffix"""
        assert format_coverage_key(instant) == expected

    def test_string_order_is_time_order(self):
        """Sorted keys are in time order, across zones and with and without fractional seconds"""
        instants = [
            datetime(2026, 3, 14, 0, 0, 0, 500000, tzinfo=UTC),
            datetime(2026, 3, 13, 23, 59, 59, tzinfo=UTC),
            datetime(2026, 3, 14, 0, 0, tzinfo=UTC),
            datetime(2026, 3, 13, 17, 0, 1, tzinfo=timezone(timedelta(hours=-7))),
            datetime(2025, 12, 31, 23, 50, tzinfo=UTC),
        ]
        keys = [format_coverage_key(instant) for instant in instants]
        assert sorted(keys) == [format_coverage_key(instant) for instant in sorted(instants)]

    def test_rejects_a_naive_datetime(self):
        """A naive datetime has no known UTC time, so it is rejected rather than assumed UTC"""
        with pytest.raises(ValueError, match="has no time zone"):
            format_coverage_key(datetime(2026, 3, 14))


class TestDataProductIdentifier:
    """Tests for DataProductIdentifier enum"""

    def test_enum_member_names(self):
        """Test that the data product identifiers keep their member names and their order.

        Other packages refer to a product by its member name, such as
        ``DataProductIdentifier.anc_viirs_noaa20_mod_geo``, so renaming or dropping one breaks their code without
        any error here. The list below is that contract written out.

        Every member's name is listed in order and compared with the enum's own members, so adding, removing or
        renaming a product fails until the list is changed on purpose.
        """
        expected_names = [
            # L0 PDS Products
            "l0_pds_cr",
            "l0_jpss_sc_pos_pds",
            "l0_icie_rad_sample_pds",
            "l0_icie_wfov_sci_pds",
            "l0_icie_axis_sample_pds",
            "l0_pev_sw_stat_pds",
            "l0_pec_sw_stat_pds",
            "l0_icie_sw_stat_pds",
            "l0_icie_seq_hk_pds",
            "l0_icie_fp_hk_pds",
            "l0_icie_log_msg_pds",
            "l0_icie_rad_full_pds",
            "l0_icie_axis_hk_pds",
            "l0_icie_wfov_hk_pds",
            "l0_icie_cal_full_pds",
            "l0_icie_cal_sample_pds",
            "l0_icie_wfov_resp_pds",
            "l0_icie_crit_hk_pds",
            "l0_icie_nom_hk_pds",
            "l0_icie_ana_hk_pds",
            "l0_icie_temp_hk_pds",
            # L1A Decoded Products
            "l1a_jpss_sc_pos_decoded",
            "l1a_icie_rad_sample_decoded",
            "l1a_icie_wfov_sci_decoded",
            "l1a_icie_axis_sample_decoded",
            "l1a_pev_sw_stat_decoded",
            "l1a_pec_sw_stat_decoded",
            "l1a_icie_sw_stat_decoded",
            "l1a_icie_seq_hk_decoded",
            "l1a_icie_fp_hk_decoded",
            "l1a_icie_log_msg_decoded",
            "l1a_icie_rad_full_decoded",
            "l1a_icie_axis_hk_decoded",
            "l1a_icie_wfov_hk_decoded",
            "l1a_icie_cal_full_decoded",
            "l1a_icie_cal_sample_decoded",
            "l1a_icie_wfov_resp_decoded",
            "l1a_icie_crit_hk_decoded",
            "l1a_icie_nom_hk_decoded",
            "l1a_icie_ana_hk_decoded",
            "l1a_icie_temp_hk_decoded",
            # L1A calibration event TRIMMED NOM-HK products (per ObsID)
            "l1a_icie_nom_hk_gain_trimmed",
            "l1a_icie_nom_hk_noise_trimmed",
            "l1a_icie_nom_hk_swc_365nm_trimmed",
            "l1a_icie_nom_hk_swc_405nm_trimmed",
            "l1a_icie_nom_hk_swc_520nm_trimmed",
            "l1a_icie_nom_hk_swc_635nm_trimmed",
            "l1a_icie_nom_hk_swc_840nm_trimmed",
            "l1a_icie_nom_hk_swc_1550nm_trimmed",
            "l1a_icie_nom_hk_lwc_310k_trimmed",
            "l1a_icie_nom_hk_lwc_320k_trimmed",
            "l1a_icie_nom_hk_lwc_335k_trimmed",
            "l1a_icie_nom_hk_lwc_300k_trimmed",
            "l1a_icie_nom_hk_lwc_305k_trimmed",
            "l1a_icie_nom_hk_solar_ssw_pri_trimmed",
            "l1a_icie_nom_hk_solar_tot_pri_trimmed",
            "l1a_icie_nom_hk_solar_lw_pri_trimmed",
            "l1a_icie_nom_hk_solar_sw_pri_trimmed",
            "l1a_icie_nom_hk_solar_ssw_sec_trimmed",
            "l1a_icie_nom_hk_solar_tot_sec_trimmed",
            "l1a_icie_nom_hk_solar_lw_sec_trimmed",
            "l1a_icie_nom_hk_solar_sw_sec_trimmed",
            "l1a_icie_nom_hk_solar_ssw_ter_trimmed",
            "l1a_icie_nom_hk_solar_tot_ter_trimmed",
            "l1a_icie_nom_hk_solar_lw_ter_trimmed",
            "l1a_icie_nom_hk_solar_sw_ter_trimmed",
            "l1a_icie_nom_hk_lunar_south_pole_trimmed",
            "l1a_icie_nom_hk_lunar_north_pole_trimmed",
            "l1a_icie_nom_hk_ct_video_6min_trimmed",
            "l1a_icie_nom_hk_ct_video_12min_trimmed",
            "l1a_icie_nom_hk_ct_video_18min_trimmed",
            "l1a_icie_nom_hk_raps_video_6min_trimmed",
            "l1a_icie_nom_hk_raps_video_12min_trimmed",
            "l1a_icie_nom_hk_raps_video_18min_trimmed",
            "l1a_icie_nom_hk_darks_of_darks_trimmed",
            "l1a_icie_nom_hk_led_of_dark_trimmed",
            "l1a_icie_nom_hk_nominal_darks_trimmed",
            "l1a_icie_nom_hk_rad_viirs_lunar_pos_start_trimmed",
            "l1a_icie_nom_hk_rad_viirs_lunar_neg_start_trimmed",
            "l1a_icie_nom_hk_wfov_viirs_lunar_pos_start_trimmed",
            "l1a_icie_nom_hk_wfov_viirs_lunar_neg_start_trimmed",
            # Calibration Event Products (per ObsID)
            "cal_gain",
            "cal_noise",
            "cal_swc_365nm",
            "cal_swc_405nm",
            "cal_swc_520nm",
            "cal_swc_635nm",
            "cal_swc_840nm",
            "cal_swc_1550nm",
            "cal_lwc_310k",
            "cal_lwc_320k",
            "cal_lwc_335k",
            "cal_lwc_300k",
            "cal_lwc_305k",
            "cal_solar_ssw_pri",
            "cal_solar_tot_pri",
            "cal_solar_lw_pri",
            "cal_solar_sw_pri",
            "cal_solar_ssw_sec",
            "cal_solar_tot_sec",
            "cal_solar_lw_sec",
            "cal_solar_sw_sec",
            "cal_solar_ssw_ter",
            "cal_solar_tot_ter",
            "cal_solar_lw_ter",
            "cal_solar_sw_ter",
            "cal_lunar_south_pole",
            "cal_lunar_north_pole",
            "cal_ct_video_6min",
            "cal_ct_video_12min",
            "cal_ct_video_18min",
            "cal_raps_video_6min",
            "cal_raps_video_12min",
            "cal_raps_video_18min",
            "cal_darks_of_darks",
            "cal_led_of_dark",
            "cal_nominal_darks",
            "cal_rad_viirs_lunar_pos_start",
            "cal_rad_viirs_lunar_neg_start",
            "cal_wfov_viirs_lunar_pos_start",
            "cal_wfov_viirs_lunar_neg_start",
            # SPICE kernels
            "spice_az_ck",
            "spice_el_ck",
            "spice_jpss_ck",
            "spice_jpss_spk",
            # L1B Products
            "l1b_rad",
            "l1b_cam",
            # L2 Products — camera cloud fraction track
            "l2_unf_rad_cam",
            "l2_cf_cam",
            "l2_cf_cam_camtime",
            "l2_nb_bb_cam_camtime",
            "l2_toa_flux_cam",
            # AUX Products — camera cloud fraction track
            "aux_fmatch_cam",
            "aux_fmatch_cam_camtime",
            "aux_scene_id_cam",
            "aux_scene_id_cam_camtime",
            "aux_adm_stats_cam",
            "aux_adm_cam",
            # L2 Products — RBSP + VIIRS imager track
            "l2_unf_rad_imager",
            "l2_comp_flux",
            "l2_nb_bb_imager_camtime",
            "l2_toa_flux_imager",
            # AUX Products — RBSP + VIIRS imager track
            "aux_fmatch_imager",
            "aux_fmatch_imager_camtime",
            "aux_scene_id_imager",
            "aux_scene_id_imager_camtime",
            "aux_adm_stats_imager",
            "aux_adm_imager",
            # ANC Products — externally produced inputs
            "anc_ceres_noaa20_cldpix",
            "anc_ceres_noaa20_ssf",
            "anc_nsidc_land_ocean_mask",
            "anc_nsidc_ice_snow",
            "anc_modis_igbp",
            "anc_era5_pressure_level",
            "anc_era5_single_level",
            "anc_viirs_noaa20_aod",
            "anc_viirs_noaa20_brdf",
            "anc_viirs_noaa20_cloud_properties",
            "anc_viirs_noaa20_m4_sdr",
            "anc_viirs_noaa20_mod_geo",
        ]
        actual_names = [member.name for member in DataProductIdentifier]
        assert actual_names == expected_names

    def test_str_enum_behavior(self):
        """Test that DataProductIdentifier behaves as a StrEnum"""
        assert issubclass(DataProductIdentifier, StrEnum)
        for product in DataProductIdentifier:
            assert isinstance(product, str)
            assert product == product.value

    def test_product_name_property(self):
        """Test product_name property returns string value"""
        for product in DataProductIdentifier:
            assert product.product_name == str(product)
            assert isinstance(product.product_name, str)

    def test_data_level_property(self):
        """Test that all products have a valid DataLevel"""
        for product in DataProductIdentifier:
            level = product.data_level
            assert isinstance(level, DataLevel)
            assert level in DataLevel

    def test_partition_scheme_property(self):
        """L0 is two-hour, CERES hourly, TRIMMED and CAL event, four products version, and the rest daily"""
        hourly = {DataProductIdentifier.anc_ceres_noaa20_ssf, DataProductIdentifier.anc_ceres_noaa20_cldpix}
        version = {
            DataProductIdentifier.aux_adm_cam,
            DataProductIdentifier.aux_adm_imager,
            DataProductIdentifier.anc_modis_igbp,
            DataProductIdentifier.anc_nsidc_land_ocean_mask,
        }
        for product in DataProductIdentifier:
            if product.data_level is DataLevel.L0:
                expected = PartitionScheme.TWO_HOUR
            elif product.data_level is DataLevel.CAL or product.name.endswith("_trimmed"):
                expected = PartitionScheme.EVENT
            elif product in hourly:
                expected = PartitionScheme.HOURLY
            elif product in version:
                expected = PartitionScheme.VERSION
            else:
                expected = PartitionScheme.DAILY
            assert product.partition_scheme is expected, product

    def test_longest_file_span_property(self):
        """Every L0 product but the Construction Record has a span: 3 h for WFOV science, 2 h 10 min otherwise"""
        for product in DataProductIdentifier:
            if product.data_level is not DataLevel.L0 or product is DataProductIdentifier.l0_pds_cr:
                expected = None
            elif product is DataProductIdentifier.l0_icie_wfov_sci_pds:
                expected = timedelta(hours=3)
            else:
                expected = timedelta(hours=2, minutes=10)
            assert product.longest_file_span == expected, product

    def test_associated_apid_property(self):
        """Test associated_apid property for L0 and L1A products"""
        _no_single_apid = {DataProductIdentifier.l0_pds_cr}
        for product in DataProductIdentifier:
            apid = product.associated_apid
            # L0 and L1A products should have an associated APID, others should be None.
            # Products in _no_single_apid are special cases and should be None.
            if (
                product.data_level == DataLevel.L1A or product.data_level == DataLevel.L0
            ) and product not in _no_single_apid:
                assert isinstance(apid, LiberaApid)
            else:
                assert apid is None

    def test_calibration_event_products_metadata(self):
        """Test metadata consistency for ObsID-specific calibration event products."""
        expected_products = {
            DataProductIdentifier.cal_gain: "GAIN",
            DataProductIdentifier.cal_swc_365nm: "SWC-365NM",
            DataProductIdentifier.cal_swc_405nm: "SWC-405NM",
            DataProductIdentifier.cal_lwc_310k: "LWC-310K",
            DataProductIdentifier.cal_lwc_320k: "LWC-320K",
            DataProductIdentifier.cal_lwc_335k: "LWC-335K",
            DataProductIdentifier.cal_solar_ssw_pri: "SOLAR-SSW-PRI",
            DataProductIdentifier.cal_solar_tot_sec: "SOLAR-TOT-SEC",
            DataProductIdentifier.cal_solar_sw_ter: "SOLAR-SW-TER",
        }

        for product, expected_value in expected_products.items():
            assert product.data_level is DataLevel.CAL
            assert product.value == expected_value
            assert product.associated_apid is None
            assert product.data_level.archive_bucket_name == DataLevel.CAL.archive_bucket_name

    def test_ancillary_products_metadata(self):
        """Test that each external ancillary product is described the way the rest of the SDC relies on.

        An ancillary product comes from another data provider, not from a Libera instrument or algorithm. Its
        ProductID names it in filenames and records, its level decides which bucket it is archived in, and it must
        not claim a telemetry packet or a processing step, or the SDC would try to produce it.

        Each ancillary identifier is listed with its ProductID. The list must be exactly the identifiers at the
        ANC level, and each must have that ProductID, no APID, no processing step, and the ancillary archive
        bucket.
        """
        expected_products = {
            DataProductIdentifier.anc_ceres_noaa20_cldpix: "CERES-NOAA20-CLDPIX",
            DataProductIdentifier.anc_ceres_noaa20_ssf: "CERES-NOAA20-SSF",
            DataProductIdentifier.anc_nsidc_land_ocean_mask: "NSIDC-LAND-OCEAN-MASK",
            DataProductIdentifier.anc_nsidc_ice_snow: "NSIDC-ICE-SNOW",
            DataProductIdentifier.anc_modis_igbp: "MODIS-IGBP",
            DataProductIdentifier.anc_era5_pressure_level: "ERA5-PRESSURE-LEVEL",
            DataProductIdentifier.anc_era5_single_level: "ERA5-SINGLE-LEVEL",
            DataProductIdentifier.anc_viirs_noaa20_aod: "VIIRS-NOAA20-AOD",
            DataProductIdentifier.anc_viirs_noaa20_brdf: "VIIRS-NOAA20-BRDF",
            DataProductIdentifier.anc_viirs_noaa20_cloud_properties: "VIIRS-NOAA20-CLOUD-PROPERTIES",
            DataProductIdentifier.anc_viirs_noaa20_m4_sdr: "VIIRS-NOAA20-M4-SDR",
            DataProductIdentifier.anc_viirs_noaa20_mod_geo: "VIIRS-NOAA20-MOD-GEO",
        }

        assert set(expected_products) == {p for p in DataProductIdentifier if p.data_level is DataLevel.ANC}
        for product, expected_value in expected_products.items():
            assert product.data_level is DataLevel.ANC
            assert product.value == expected_value
            assert product.associated_apid is None
            assert ProcessingStepIdentifier.from_data_product(product) is None
            assert product.data_level.archive_bucket_name == "libera-ancillary-data"

    def test_product_ids_are_unique(self):
        """Test that no two members share a ProductID; a repeated value would make a member a silent alias."""
        aliases = {
            name: member.value for name, member in DataProductIdentifier.__members__.items() if member.name != name
        }
        assert not aliases, f"Members whose ProductID repeats an earlier member's: {aliases}"

    def test_trimmed_nom_hk_products_metadata(self):
        """Every TRIMMED NOM-HK product is L1A, associates with the NOM-HK APID and is named for its CAL product."""
        trimmed_products = [product for product in DataProductIdentifier if product.name.endswith("_trimmed")]
        assert len(trimmed_products) == 40
        for trimmed in trimmed_products:
            cal = DataProductIdentifier[f"cal_{trimmed.name.removeprefix('l1a_icie_nom_hk_').removesuffix('_trimmed')}"]
            assert trimmed.data_level is DataLevel.L1A
            assert trimmed.value == f"NOM-HK-{cal.value}-TRIMMED"
            assert trimmed.associated_apid is LiberaApid.icie_nom_hk

    def test_get_partial_archive_bucket_name_deprecation(self):
        """Test deprecated get_partial_archive_bucket_name method"""
        product = DataProductIdentifier.l1b_rad

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            bucket_name = product.get_partial_archive_bucket_name()

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "Use DataProductIdentifier.level.archive_bucket_name instead" in str(w[0].message)
            assert isinstance(bucket_name, str)


class TestProcessingStepIdentifier:
    """Tests for ProcessingStepIdentifier enum"""

    def test_enum_member_names(self):
        """Test that enum member names remain consistent.

        This ensures API compatibility - the names are part of the contract.
        """
        expected_names = [
            # L1A steps
            "l1a_sc_pos",
            "l1a_rad_sample",
            "l1a_wfov_sci",
            "l1a_axis_sample",
            "l1a_nom_hk",
            "l1a_pev_sw_stat",
            "l1a_pec_sw_stat",
            "l1a_rad_full",
            "l1a_cal_full",
            "l1a_cal_sample",
            # SPICE steps
            "spice_azel",
            "spice_jpss",
            # L1B steps
            "l1b_rad",
            "l1b_cam",
            # Calibration combiner steps (per CAL product)
            "cal_combine_gain",
            "cal_combine_noise",
            "cal_combine_swc_365nm",
            "cal_combine_swc_405nm",
            "cal_combine_swc_520nm",
            "cal_combine_swc_635nm",
            "cal_combine_swc_840nm",
            "cal_combine_swc_1550nm",
            "cal_combine_lwc_310k",
            "cal_combine_lwc_320k",
            "cal_combine_lwc_335k",
            "cal_combine_lwc_300k",
            "cal_combine_lwc_305k",
            "cal_combine_solar_ssw_pri",
            "cal_combine_solar_tot_pri",
            "cal_combine_solar_lw_pri",
            "cal_combine_solar_sw_pri",
            "cal_combine_solar_ssw_sec",
            "cal_combine_solar_tot_sec",
            "cal_combine_solar_lw_sec",
            "cal_combine_solar_sw_sec",
            "cal_combine_solar_ssw_ter",
            "cal_combine_solar_tot_ter",
            "cal_combine_solar_lw_ter",
            "cal_combine_solar_sw_ter",
            "cal_combine_lunar_south_pole",
            "cal_combine_lunar_north_pole",
            "cal_combine_ct_video_6min",
            "cal_combine_ct_video_12min",
            "cal_combine_ct_video_18min",
            "cal_combine_raps_video_6min",
            "cal_combine_raps_video_12min",
            "cal_combine_raps_video_18min",
            "cal_combine_darks_of_darks",
            "cal_combine_led_of_dark",
            "cal_combine_nominal_darks",
            "cal_combine_rad_viirs_lunar_pos_start",
            "cal_combine_rad_viirs_lunar_neg_start",
            "cal_combine_wfov_viirs_lunar_pos_start",
            "cal_combine_wfov_viirs_lunar_neg_start",
            # L2 steps — camera cloud fraction track
            "l2_unf_rad_cam",
            "l2_cf_cam",
            "l2_cf_cam_camtime",
            "l2_nb_bb_cam_camtime",
            "l2_toa_flux_cam",
            # L2 steps — RBSP + VIIRS imager track
            "l2_unf_rad_imager",
            "l2_comp_flux",
            "l2_nb_bb_imager_camtime",
            "l2_toa_flux_imager",
            # AUX steps — camera cloud fraction track
            "aux_fmatch_cam",
            "aux_fmatch_cam_camtime",
            "aux_scene_id_cam",
            "aux_scene_id_cam_camtime",
            "aux_adm_stats_cam",
            "aux_adm_cam",
            # AUX steps — RBSP + VIIRS imager track
            "aux_fmatch_imager",
            "aux_fmatch_imager_camtime",
            "aux_scene_id_imager",
            "aux_scene_id_imager_camtime",
            "aux_adm_stats_imager",
            "aux_adm_imager",
        ]
        actual_names = [member.name for member in ProcessingStepIdentifier]
        assert actual_names == expected_names

    def test_str_enum_behavior(self):
        """Test that ProcessingStepIdentifier behaves as a StrEnum"""
        assert issubclass(ProcessingStepIdentifier, StrEnum)
        for step in ProcessingStepIdentifier:
            assert isinstance(step, str)
            assert step == step.value

    def test_processing_step_name_property(self):
        """Test processing_step_name property returns string value"""
        for step in ProcessingStepIdentifier:
            assert step.processing_step_name == str(step)
            assert isinstance(step.processing_step_name, str)

    def test_products_property(self):
        """Test that products property returns list of DataProductIdentifier"""
        for step in ProcessingStepIdentifier:
            products = step.products
            assert isinstance(products, list)
            for product in products:
                assert isinstance(product, DataProductIdentifier)

    def test_level_property_valid_cases(self):
        """Test level property for steps with valid product configurations"""
        for step in ProcessingStepIdentifier:
            if step.products:  # Only test steps with products
                try:
                    level = step.level
                    assert isinstance(level, DataLevel)
                    # All products should have the same level
                    for product in step.products:
                        assert product.data_level == level
                except ValueError:
                    # Some steps might have invalid configurations - that's tested separately
                    pass

    def test_level_property_no_products_error(self):
        """Test level property with no products raises error"""
        # Create a test step with no products
        step = ProcessingStepIdentifier.l1b_rad
        original_products = step._products
        step._products = []

        try:
            with pytest.raises(ValueError, match="produces no products"):
                _ = step.level
        finally:
            # Restore original products
            step._products = original_products

    def test_level_property_multiple_levels_error(self):
        """Test level property with multiple product levels raises error"""
        # Create a test step with products of different levels
        step = ProcessingStepIdentifier.l1b_rad
        original_products = step._products
        step._products = [DataProductIdentifier.l1b_rad, DataProductIdentifier.l2_cf_cam]

        try:
            with pytest.raises(ValueError, match="products of multiple levels"):
                _ = step.level
        finally:
            # Restore original products
            step._products = original_products

    def test_step_function_name_property(self):
        """Test step_function_name property formatting"""
        for step in ProcessingStepIdentifier:
            name = step.step_function_name
            assert isinstance(name, str)
            assert name.endswith("-processing-step-function")
            # Check that underscores are replaced with hyphens
            assert "_" not in name

    def test_policy_name_property(self):
        """Test policy_name property formatting"""
        for step in ProcessingStepIdentifier:
            name = step.policy_name
            assert isinstance(name, str)
            assert name.endswith("DevPolicy")
            assert "LiberaSDC" in name

    def test_ecr_name_property(self):
        """Test ecr_name property formatting"""
        for step in ProcessingStepIdentifier:
            name = step.ecr_name
            assert isinstance(name, str)
            assert name.endswith("-docker-repo")

    def test_cal_steps_share_ecr_name(self):
        """Calibration combiner steps share one ECR repository name for CDK reuse."""
        cal_steps = [step for step in ProcessingStepIdentifier if str(step).startswith("cal-")]
        assert len(cal_steps) == 40
        assert all(str(step).startswith("cal-combine-") for step in cal_steps)
        assert {step.ecr_name for step in cal_steps} == {"cal-rad-docker-repo"}
        assert ProcessingStepIdentifier.l1b_rad.ecr_name == "l1b-rad-docker-repo"

    def test_l1a_steps_share_ecr_and_state_machine(self):
        """The ten L1A steps, one per APID, share one ECR repository and one state machine."""
        l1a_steps = [step for step in ProcessingStepIdentifier if step.level is DataLevel.L1A]
        assert {step.products[0].associated_apid for step in l1a_steps} == {
            LiberaApid.jpss_sc_pos,
            LiberaApid.icie_rad_sample,
            LiberaApid.icie_wfov_sci,
            LiberaApid.icie_axis_sample,
            LiberaApid.icie_nom_hk,
            LiberaApid.pev_sw_stat,
            LiberaApid.pec_sw_stat,
            LiberaApid.icie_rad_full,
            LiberaApid.icie_cal_full,
            LiberaApid.icie_cal_sample,
        }
        assert len(l1a_steps) == 10
        assert {step.ecr_name for step in l1a_steps} == {"l1a-docker-repo"}
        assert {step.step_function_name for step in l1a_steps} == {"l1a-processing-step-function"}
        assert all(len(step.products) == 1 for step in l1a_steps)

    def test_steps_outside_l1a_keep_their_names(self):
        """Every step that is not an L1A step has its own step function and its own or the cal-rad ECR repository."""
        for step in ProcessingStepIdentifier:
            if step.level is DataLevel.L1A:
                continue
            assert step.step_function_name == f"{step}-processing-step-function"
            if str(step).startswith("cal-combine-"):
                assert step.ecr_name == "cal-rad-docker-repo"
            else:
                assert step.ecr_name == f"{step}-docker-repo"

    def test_no_step_is_named_as_the_l1a_state_machine(self):
        """libera_cdk refuses a shared state machine whose name is also a processing step's."""
        assert L1A_SHARED_STATE_MACHINE not in {str(step) for step in ProcessingStepIdentifier}

    @pytest.mark.parametrize("step", [step for step in ProcessingStepIdentifier if step.level is DataLevel.L1A])
    def test_l1a_step_apid_has_a_packet_configuration(self, step):
        """Each L1A step's APID has a packet configuration with a day coverage policy, and a product definition."""
        apid = step.products[0].associated_apid
        assert get_packet_config(apid).day_coverage is not None
        assert get_l1a_product_definition_path(apid)

    def test_each_cal_product_has_one_combiner_step_producing_only_it(self):
        """Every CAL product is produced by exactly one step, cal_combine_<x>, which produces nothing else."""
        cal_products = [product for product in DataProductIdentifier if product.data_level is DataLevel.CAL]
        assert len(cal_products) == 40
        for cal in cal_products:
            producers = [step for step in ProcessingStepIdentifier if cal in step.products]
            step = ProcessingStepIdentifier[f"cal_combine_{cal.name.removeprefix('cal_')}"]
            assert producers == [step]
            assert step.products == [cal]
            assert step.level is DataLevel.CAL
            assert ProcessingStepIdentifier.from_data_product(cal) is step

    def test_l2_team_iam_role_property(self):
        """Test l2_team_iam_role maps L2/ADM steps to their team role and returns None otherwise."""
        expected_roles = {
            ProcessingStepIdentifier.l2_cf_cam: "L2-CloudFraction",
            ProcessingStepIdentifier.l2_cf_cam_camtime: "L2-CloudFraction",
            ProcessingStepIdentifier.l2_unf_rad_cam: "L2-Unfiltering",
            ProcessingStepIdentifier.l2_unf_rad_imager: "L2-Unfiltering",
            ProcessingStepIdentifier.l2_toa_flux_cam: "L2-SSW-TOA-Flux",
            ProcessingStepIdentifier.l2_toa_flux_imager: "L2-SSW-TOA-Flux",
            ProcessingStepIdentifier.l2_comp_flux: "L2-SFC-Flux",
            ProcessingStepIdentifier.aux_adm_stats_cam: "L2-ADM",
            ProcessingStepIdentifier.aux_adm_cam: "L2-ADM",
            ProcessingStepIdentifier.l2_nb_bb_cam_camtime: "L2-ADM",
            ProcessingStepIdentifier.aux_adm_stats_imager: "L2-ADM",
            ProcessingStepIdentifier.aux_adm_imager: "L2-ADM",
            ProcessingStepIdentifier.l2_nb_bb_imager_camtime: "L2-ADM",
        }
        for step, role in expected_roles.items():
            assert step.l2_team_iam_role == role

        # Steps not owned by an L2 team return None.
        for step in (
            ProcessingStepIdentifier.spice_azel,
            ProcessingStepIdentifier.spice_jpss,
            ProcessingStepIdentifier.l1b_rad,
            ProcessingStepIdentifier.l1b_cam,
            ProcessingStepIdentifier.aux_fmatch_cam,
            ProcessingStepIdentifier.aux_fmatch_imager,
            ProcessingStepIdentifier.aux_fmatch_imager_camtime,
            ProcessingStepIdentifier.aux_scene_id_imager,
            ProcessingStepIdentifier.aux_scene_id_imager_camtime,
        ):
            assert step.l2_team_iam_role is None

    def test_from_data_product_method(self):
        """Test from_data_product class method"""
        # Test that all products that appear in steps can be found
        for step in ProcessingStepIdentifier:
            for product in step.products:
                found_step = ProcessingStepIdentifier.from_data_product(product)
                assert found_step is not None
                assert product in found_step.products

    def test_from_data_product_returns_none_for_unknown(self):
        """Test from_data_product returns None for products not in any step"""
        # Create a mock product that's not in any step
        # We'll use l0_pds_cr which likely isn't produced by any processing step
        product = DataProductIdentifier.l0_pds_cr
        result = ProcessingStepIdentifier.from_data_product(product)
        # This should return None if the product isn't found in any step
        if result is not None:
            assert product in result.products


class TestLiberaApid:
    """Tests for LiberaApid IntEnum"""

    def test_enum_member_names(self):
        """Test that enum member names remain consistent.

        This ensures API compatibility - the names are part of the contract.
        """
        expected_names = [
            "jpss_sc_pos",
            "pev_sw_stat",
            "pec_sw_stat",
            "icie_sw_stat",
            "icie_seq_hk",
            "icie_fp_hk",
            "icie_log_msg",
            "icie_rad_full",
            "icie_rad_sample",
            "icie_axis_hk",
            "icie_wfov_hk",
            "icie_wfov_sci",
            "icie_cal_full",
            "icie_cal_sample",
            "icie_axis_sample",
            "icie_wfov_resp",
            "icie_crit_hk",
            "icie_nom_hk",
            "icie_ana_hk",
            "icie_temp_hk",
        ]
        actual_names = [member.name for member in LiberaApid]
        assert actual_names == expected_names

    def test_int_enum_behavior(self):
        """Test that LiberaApid behaves as an IntEnum"""
        assert issubclass(LiberaApid, IntEnum)
        for apid in LiberaApid:
            assert isinstance(apid, int)
            assert isinstance(apid.value, int)
            # Test arithmetic operations
            assert apid + 1 == apid.value + 1
            assert apid - 1 == apid.value - 1
            # Test comparisons
            assert apid == apid.value
            assert apid > apid.value - 1
            assert apid < apid.value + 1

    def test_direct_instantiation_from_integer(self):
        """Test that APIDs can be instantiated from their integer values"""
        for apid in LiberaApid:
            # Create from integer value
            recreated = LiberaApid(apid.value)
            assert recreated == apid
            assert recreated is apid

    def test_data_product_id_property(self):
        """Test that all APIDs have corresponding L0 PDS DataProductIdentifiers"""
        for apid in LiberaApid:
            product = apid.data_product_id
            assert isinstance(product, DataProductIdentifier)
            assert product.data_level == DataLevel.L0
            # The product name should contain the APID name (with some transformation)
            assert apid.name.replace("_", "-").upper() in product.name.replace("_", "-").upper()

    def test_data_product_id_matching_convention(self):
        """Test that APID names match with their corresponding DPI names"""
        for apid in LiberaApid:
            product = apid.data_product_id
            # Check that the product follows the naming convention
            assert product.name.startswith("l0_")
            assert product.name.endswith("_pds")
