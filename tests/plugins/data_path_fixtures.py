"""Pytest plugin module for test data paths"""

import shutil
import sys
from pathlib import Path

import pytest

from libera_utils.constants import DataProductIdentifier

# The SDC-named IGBP zip in tests/test_data/footprint_matching. It holds one shortened real tile, the one
# FMATCH_REAL_ZIP_MEMBER_SAMPLES names.
FMATCH_REAL_ZIP_NAMES: dict[DataProductIdentifier, str] = {
    DataProductIdentifier.anc_modis_igbp: "MODIS-IGBP_061_2025_R20261020T120000000000.zip",
}
# The shortened real tile the zip in FMATCH_REAL_ZIP_NAMES holds, as kept loose in the same directory. The zip holds
# it under this name without "_subset".
FMATCH_REAL_ZIP_MEMBER_SAMPLES: dict[DataProductIdentifier, str] = {
    DataProductIdentifier.anc_modis_igbp: "MCD12Q1.A2025001.h21v07.061.2026293135651_subset.hdf",
}


# Paths to test data directories
# ------------------------------
@pytest.fixture(scope="session")
def test_data_path():
    """Returns the Path to the test_data directory"""
    return Path(str(sys.modules[__name__.split(".")[0]].__file__)).parent / "test_data"


@pytest.fixture(scope="session")
def spice_test_data_path(test_data_path):
    """Returns the spice subdirectory of the test_data directory
    This directory contains kernel that are either generated (SPK and CK) or dynamically downloaded.
    Any kernels that are available directly in the libera_utils/data directory should be sourced from there.
    """
    return test_data_path / "spice"


@pytest.fixture(scope="session")
def product_definitions_test_data_path(test_data_path):
    """Returns the product_definitions subdirectory of the test_data directory

    This directory contains yml product/project definition files used for proper NetCDF4 file creation
    """
    return test_data_path / "product_definitions"


# Paths to commonly used test data files
# --------------------------------------
@pytest.fixture(scope="session")
def test_txt(test_data_path):
    """Path to a simple txt file"""
    return test_data_path / "testtextfile.txt"


@pytest.fixture(scope="session")
def test_hdf5(test_data_path):
    """Path to a simple hdf5 file"""
    return test_data_path / "testhdf5file.he5"


@pytest.fixture(scope="session")
def test_txt_gz(test_data_path):
    """Path to a gzipped version of the simple txt file"""
    return test_data_path / "testtextfile.txt.gz"


# JPSS-1 PDS Data
# ---------------
@pytest.fixture(scope="session")
def test_jpss_manifest(test_data_path):
    """Path to test JPSS manifest file"""
    return test_data_path / "LIBERA_INPUT_MANIFEST_01GDHWG4R0W8KXWY0KRDD6BZTT.json"


@pytest.fixture(scope="session")
def test_jpss1_cr_1(test_data_path):
    """Path to test JPSS-1 construction record"""
    return test_data_path / "packets/jpss1_sc_pos_packets/P1590011AAAAAAAAAAAAAT21099051420500.PDS"


@pytest.fixture(scope="session")
def test_jpss1_pds_file_1(test_data_path):
    """Path to the test JPSS-1 PDS file associated with construction record 1"""
    return test_data_path / "packets/jpss1_sc_pos_packets/P1590011AAAAAAAAAAAAAT21099051420501.PDS"


@pytest.fixture(scope="session")
def test_jpss1_cr_2(test_data_path):
    """Path to test JPSS-1 construction record"""
    return test_data_path / "packets/jpss1_sc_pos_packets/P1590011AAAAAAAAAAAAAT21099065436900.PDS"


@pytest.fixture(scope="session")
def test_jpss1_pds_file_2(test_data_path):
    """Path to the test JPSS-1 PDS file associated with construction record 2"""
    return test_data_path / "packets/jpss1_sc_pos_packets/P1590011AAAAAAAAAAAAAT21099065436901.PDS"


@pytest.fixture(scope="session")
def test_jpss1_cr_3(test_data_path):
    """Path to test JPSS-1 construction record"""
    return test_data_path / "packets/jpss1_sc_pos_packets/P1590011AAAAAAAAAAAAAT21099091211400.PDS"


@pytest.fixture(scope="session")
def test_jpss1_pds_file_3(test_data_path):
    """Path to the test JPSS-1 PDS file associated with construction record 3"""
    return test_data_path / "packets/jpss1_sc_pos_packets/P1590011AAAAAAAAAAAAAT21099091211401.PDS"


# JPSS-4 PDS Data
# ---------------
@pytest.fixture(scope="session")
def test_jpss4_cr_1(test_data_path):
    """Path to test JPSS4 construction record"""
    return test_data_path / "packets/jpss4_sc_pos_packets/P1790011AAAAAAAAAAAAAT25255141303500.PDS"


@pytest.fixture(scope="session")
def test_jpss4_pds_file_1(test_data_path):
    """Path to the test JPSS4 PDS file associated with construction record 1"""
    return test_data_path / "packets/jpss4_sc_pos_packets/P1790011AAAAAAAAAAAAAT25255141303501.PDS"


# Libera ISTR Packets
# -------------------
@pytest.fixture(scope="session")
def test_ccsds_2025_218_18_37_32(test_data_path):
    """See test_data/packets/libera_istr_packets/notes.md for details"""
    return test_data_path / "packets/libera_istr_packets/ccsds_2025_218_18_37_32"


@pytest.fixture(scope="session")
def test_ccsds_2025_218_18_41_30(test_data_path):
    """See test_data/packets/libera_istr_packets/notes.md for details"""
    return test_data_path / "packets/libera_istr_packets/ccsds_2025_218_18_41_30"


@pytest.fixture(scope="session")
def test_ccsds_2025_221_16_56_48(test_data_path):
    """See test_data/packets/libera_istr_packets/notes.md for details"""
    return test_data_path / "packets/libera_istr_packets/ccsds_2025_221_16_56_48"


@pytest.fixture(scope="session")
def test_ccsds_2025_221_17_17_58(test_data_path):
    """See test_data/packets/libera_istr_packets/notes.md for details"""
    return test_data_path / "packets/libera_istr_packets/ccsds_2025_221_17_17_58"


@pytest.fixture(scope="session")
def test_istr_gain_event(test_data_path):
    """ISTR gain calibration event packet file.
    Contains: icie_rad_full (1035), icie_cal_full (1043), and other standard ICIE packets.
    """
    return test_data_path / "packets/libera_istr_packets/ccsds_2025_218_12_10_06"


@pytest.fixture(scope="session")
def test_iov_swc_event(test_data_path):
    """IOV Short Wave Cal event packet file.
    Contains: pev_sw_stat (1000), pec_sw_stat (1002), icie_cal_sample (1044),
              and other standard ICIE packets.
    """
    return test_data_path / "packets/libera_iov_packets/ccsds_2025_346_13_29_47"


@pytest.fixture(scope="session")
def test_ditl_camera_with_duplicate_packet(test_data_path):
    """Contains: icie_wfov_sci (1040) with a duplicate packet at 2028-02-15T13:17:03.095685
    See test_data/packets/libera_ditl_packets/notes.md for full details of packet contents.
    """
    return test_data_path / "packets/libera_ditl_packets/ccsds_2025_318_13_16_34"


@pytest.fixture(scope="session")
def test_iov_demux_nom_hk(test_data_path):
    """Demuxed IOV NOM-HK (1057) ground CCSDS file holding one RAD ObsID 257 calibration run on 2025-12-12.

    See test_data/packets/libera_iov_demux/notes.md for its contents.
    """
    return test_data_path / "packets/libera_iov_demux/LIBERA_SDC_1057_ccsds_2025_346_12_00_00"


@pytest.fixture(scope="session")
def test_ditl_demux_path(test_data_path):
    """Directory of demuxed single-APID ground CCSDS files.

    See test_data/packets/libera_ditl_demux/notes.md for the per-file contents.
    """
    return test_data_path / "packets/libera_ditl_demux"


# SPICE test data
# ---------------
@pytest.fixture(scope="session")
def test_lsk(spice_test_data_path):
    """Path to the LSK stored in the test_data directory to provide a single configuration for all tests"""
    return spice_test_data_path / "naif0012.tls"


@pytest.fixture(scope="session")
def test_jpss_ck(spice_test_data_path):
    """Path to the testing JPSS CK stored in the test_data directory to provide a single configuration for all tests"""
    return spice_test_data_path / "LIBERA_SPICE_JPSS_V2-1-0_20210408T235850_20210409T015849_R20230420T123456000000.bc"


@pytest.fixture(scope="session")
def test_jpss_spk(spice_test_data_path):
    """Path to the testing JPSS SPK stored in the test_data directory to provide a single configuration for all tests"""
    return spice_test_data_path / "LIBERA_SPICE_JPSS_V2-1-0_20210408T235850_20210409T015849_R20230420T123456000000.bsp"


@pytest.fixture(scope="session")
def test_de_spk(spice_test_data_path):
    """Path to the testing default ephemeris kernel stored in the test_data directory
    to provide a single configuration for all tests"""
    return spice_test_data_path / "de440s.bsp"


@pytest.fixture(scope="session")
def test_pck(spice_test_data_path):
    """Path to the testing standard text planetary constants kernel (PCK) stored in the test_data directory
    to provide a single configuration for all tests"""
    return spice_test_data_path / "pck00010.tpc"


@pytest.fixture(scope="session")
def test_naif_text_pck(spice_test_data_path):
    """Text PCK used as the NAIF generic kernel in tests/test_data/spice (KernelManager base load)."""
    return spice_test_data_path / "pck00011.tpc"


@pytest.fixture(scope="session")
def test_earth_assoc_itrf93_fk(spice_test_data_path):
    """Earth body to ITRF93 association frame kernel in tests/test_data/spice."""
    return spice_test_data_path / "earth_assoc_itrf93.tf"


@pytest.fixture(scope="session")
def test_itrf93_pck(spice_test_data_path):
    """Path to the testing high precision planetary constants kernel (PCK) stored in the test_data directory
    to provide a single configuration for all tests"""
    return spice_test_data_path / "earth_000101_211220_210926.bpc"


@pytest.fixture(scope="session")
def test_earth_predict_pck(spice_test_data_path):
    """Extended Earth predict binary PCK in tests/test_data/spice (stub for local NAIF loads)."""
    return spice_test_data_path / "earth_2025_250826_2125_predict.bpc"


# Test L1A products
# -----------------
@pytest.fixture(scope="session")
def test_l1a_sc_pos_product_file(test_data_path: Path) -> Path:
    """Path to a test L1A spacecraft position product file
    This product was generated from JPSS4 test data packets.
    """
    return (
        test_data_path
        / "l1a"
        / "LIBERA_L1A_SC-POS-DECODED_V5-2-1_20250819T041329_20250819T043128_R20251124T192108000000.nc"
    )


@pytest.fixture(scope="session")
def test_l1a_axis_sample_product_file(test_data_path: Path) -> Path:
    """Path to a test L1A az and el axis sample product file
    This product was generated from ISTR ground test data packets.
    """
    return (
        test_data_path
        / "l1a"
        / "LIBERA_L1A_AXIS-SAMPLE-DECODED_V5-2-1_20250809T171756_20250809T171904_R20251124T192108000000.nc"
    )


@pytest.fixture(scope="session")
def test_l1a_nom_hk_obsid_trim_subset(test_data_path: Path) -> Path:
    """Compact NOM-HK-DECODED subset for ObsID trim integration tests.

    Sliced from DITL granule
    ``LIBERA_L1A_NOM-HK-DECODED_V5-8-5RC1_20280213T020114_20280213T040013_R20260612T174745000000.nc``
    keeping RAD cal runs 257 (SWC-405NM), 385 (SOLAR-TOT-PRI), and 386 (SOLAR-LW-PRI)
    plus a thin pad of non-cal packets around each run.
    """
    return (
        test_data_path
        / "l1a"
        / "LIBERA_L1A_NOM-HK-DECODED_V5-8-5RC1_20280213T021705_20280213T040005_R20260612T174745000000.nc"
    )


# Test configuration files
# ------------------------
@pytest.fixture(scope="session")
def test_product_definition(product_definitions_test_data_path):
    """Path to an example product description yaml file for unit testing"""
    return product_definitions_test_data_path / "unit_test_product_definition.yml"


@pytest.fixture(scope="session")
def test_worker_compression_product_definition(product_definitions_test_data_path):
    """Path to a camera-shaped product definition for worker-compressed writes"""
    return product_definitions_test_data_path / "test_worker_compression_product_definition.yml"


@pytest.fixture(scope="session")
def test_camera_product_definition(product_definitions_test_data_path):
    """Path to a full camera product definition yaml file for unit testing

    This file contains a complete LiberaDataProductDefinition for camera data products,
    including attributes, coordinates, and variables sections.
    """
    return product_definitions_test_data_path / "test_camera_product_definition.yml"


@pytest.fixture(scope="session")
def test_l1a_product_definition_file(test_data_path: Path) -> Path:
    """Path to test L1A product definition YAML file.

    This product definition describes the expected structure of L1A
    datasets used in kernel maker unit tests.
    """
    return test_data_path / "product_definitions" / "test_l1a_product_definition.yml"


@pytest.fixture(scope="session")
def fmatch_real_data_path(test_data_path):
    """Path to shortened real granules for footprint matching: the readers' ancillary inputs and a CF-CAM product.

    Each file is cut from a real granule with its values unchanged, or is an SDC-named zip holding such a file; see
    the README.md in that directory for each file's source granule and what was kept.
    """
    return test_data_path / "footprint_matching"


def add_one_day_nise_age(path: Path) -> Path:
    """Write an ``Age`` SDS of 1 beside each hemisphere's ``Extent`` SDS of a NISE granule, in place.

    The checked-in NISE_A2 subset dropped the ``Age`` fields, which the reader needs to date each pixel; one day dates
    every pixel a day before the file's date, the newest data a NISE file holds (NSIDC, NISE_A2 user guide, Table 1,
    "age (in days) before the date of the data file"; no surface class of a distributed granule has an ``Age`` of 0).
    Each ``Age`` takes its ``Extent``'s shape and dimension names, so the reader finds it by hemisphere as in a
    distributed granule.

    Parameters
    ----------
    path : Path
        A NISE HDF-EOS file with an ``Extent`` SDS per hemisphere and no ``Age``.

    Returns
    -------
    Path
        ``path``.
    """
    import numpy as np  # noqa: PLC0415
    import pyhdf.SD as sd  # noqa: PLC0415

    hdf = sd.SD(str(path), sd.SDC.WRITE)
    try:
        extents = []
        for index in range(hdf.info()[0]):
            sds = hdf.select(index)
            name, _rank, dims = sds.info()[:3]
            if name == "Extent":
                extents.append(([sds.dim(axis).info()[0] for axis in range(len(dims))], tuple(dims)))
            sds.endaccess()
        for dim_names, shape in extents:
            age = hdf.create("Age", sd.SDC.UINT8, shape)
            for axis, dim_name in enumerate(dim_names):
                age.dim(axis).setname(dim_name)
            age[:] = np.ones(shape, dtype=np.uint8)
            age.endaccess()
    finally:
        hdf.end()
    return path


@pytest.fixture(scope="session")
def fmatch_real_ancillary_granules(fmatch_real_data_path, tmp_path_factory) -> dict[str, Path]:
    """The shortened real granule each FMATCH ancillary reader reads, by reader key.

    Every granule covers 2026-06-11, the day of the synthetic L1B input, except CLDPIX (2020-04-10) and IGBP's annual
    map (2025). ``README.md`` in ``fmatch_real_data_path`` says what each was cut from. The NISE granule is a session
    copy with an ``Age`` SDS of 1 added (see :func:`add_one_day_nise_age`), since the subset dropped it.
    """
    names = {
        "CLDPIX": "CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.2020041015_subset.nc",
        "ERA5_Pressure": "era5_pressure_levels_20260611T00_subset.nc",
        "ERA5_Surface": "era5_single_levels_20260611T00_subset.nc",
        "CERES_SSF": "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.2026061100_subset.nc",
        "IGBP": FMATCH_REAL_ZIP_MEMBER_SAMPLES[DataProductIdentifier.anc_modis_igbp],
        "NISE": "NISE_AMSR2_20260611_subset.HDFEOS",
        "VIIRS_AOD": "AERDB_D3_VIIRS_NOAA20.A2026162.021.2026166001045_subset.nc",
    }
    granules = {reader_key: fmatch_real_data_path / name for reader_key, name in names.items()}
    nise_copy = tmp_path_factory.mktemp("nise-with-age") / names["NISE"]
    shutil.copy(granules["NISE"], nise_copy)
    granules["NISE"] = add_one_day_nise_age(nise_copy)
    return granules


@pytest.fixture(scope="session")
def fmatch_real_ancillary_zips(fmatch_real_data_path) -> dict[DataProductIdentifier, Path]:
    """The SDC-named IGBP zip in ``fmatch_real_data_path``.

    The zip holds one shortened real tile, the file named in ``FMATCH_REAL_ZIP_MEMBER_SAMPLES``, under its upstream
    name. ``README.md`` in ``fmatch_real_data_path`` says how the zip was built.
    """
    return {product_id: fmatch_real_data_path / name for product_id, name in FMATCH_REAL_ZIP_NAMES.items()}


@pytest.fixture
def scene_id_test_data_path(test_data_path):
    """Path to folder containing scene ID integration test files"""
    return test_data_path / "scene_id"
