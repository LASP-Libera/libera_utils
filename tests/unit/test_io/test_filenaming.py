"""Tests for filenaming module"""

import datetime as dt
import re
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from cloudpathlib import S3Path
from ulid import ULID

from libera_utils.constants import (
    DataLevel,
    DataProductIdentifier,
    LiberaApid,
    ManifestType,
    PartitionScheme,
    ProcessingStepIdentifier,
)
from libera_utils.io import filenaming
from tests.plugins.data_path_fixtures import FMATCH_REAL_ZIP_MEMBER_SAMPLES, FMATCH_REAL_ZIP_NAMES


@pytest.mark.parametrize(
    ("filename", "filename_type"),
    [
        ("/some/fake/path/P1590011SOMESCIENCEAAA99030231459001.PDS", filenaming.L0Filename),
        (Path("/fake-path/P1590011SOMESCIENCEAAA99030231459001.PDS"), filenaming.L0Filename),
        ("s3://fake-bucket/P1590011SOMESCIENCEAAA99030231459001.PDS", filenaming.L0Filename),
        ("/data/LIBERA_SDC_1040_ccsds_2025_318_12_00_00", filenaming.LiberaGroundCcsdsFilename),
        (Path("/data/LIBERA_SDC_1057_ccsds_2025_318_12_00_00"), filenaming.LiberaGroundCcsdsFilename),
        ("s3://bucket/dropbox/LIBERA_SDC_11_ccsds_2025_346_12_00_00", filenaming.LiberaGroundCcsdsFilename),
        (
            "/some/fake/path/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            filenaming.LiberaDataProductFilename,
        ),
        (
            "/some/fake/path/LIBERA_L2_CF-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            filenaming.LiberaDataProductFilename,
        ),
        (
            "/some/foobar/path/LIBERA_SPICE_JPSS-SPK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bsp",
            filenaming.LiberaDataProductFilename,
        ),
        (
            "/some/foobar/path/LIBERA_SPICE_JPSS-CK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bc",
            filenaming.LiberaDataProductFilename,
        ),
        (
            "/some/fake/path/LIBERA_AUX_ADM-CAM_V3-14-159_R20270102T112233000000.nc",
            filenaming.LiberaVersionPartitionedDataProductFilename,
        ),
        (
            "s3://fake-bucket/LIBERA_AUX_ADM-IMAGER_V1-0-0_R20270102T112233000000.nc",
            filenaming.LiberaVersionPartitionedDataProductFilename,
        ),
    ],
)
def test_from_filename(filename, filename_type):
    """Test factory method that automatically figures out what type of filename it was passed"""
    assert isinstance(filenaming.AbstractValidFilename.from_file_path(filename), filename_type)


@pytest.mark.parametrize(
    ("filename", "parent_path", "expected_path"),
    [
        (
            "/ignore/this/P1590011SOMESCIENCEAAA99030231459001.PDS",
            "s3://my-bucket",
            S3Path("s3://my-bucket/PDS/0011/P1590011SOMESCIENCEAAA99030231459001.PDS"),
        ),
        (
            "/ignore/this/LIBERA_SDC_1040_ccsds_2025_318_12_00_00",
            "s3://my-l0-bucket",
            S3Path("s3://my-l0-bucket/GroundCCSDS/1040/2025/11/14/LIBERA_SDC_1040_ccsds_2025_318_12_00_00"),
        ),
        (
            "/ignore/this/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            "/absolute/local",
            Path(
                "/absolute/local/CAM/2027/01/02/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"
            ),
        ),
        (
            "LIBERA_L2_CF-CAM_V3-14-159_20270102T000000_20270103T000000_R20270103T080910123456.nc",
            "/absolute/local",
            Path(
                "/absolute/local/CF-CAM/2027/01/02/"
                "LIBERA_L2_CF-CAM_V3-14-159_20270102T000000_20270103T000000_R20270103T080910123456.nc"
            ),
        ),
        (
            "ignore/relative/LIBERA_SPICE_JPSS-SPK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bsp",
            "/absolute/local",
            Path(
                "/absolute/local/JPSS-SPK/2027/01/02/"
                "LIBERA_SPICE_JPSS-SPK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bsp"
            ),
        ),
        (
            # The archive prefix follows the derived applicable date (midpoint of the time range), not utc_start
            "LIBERA_SPICE_AZROT-CK_V3-14-159_20270101T010203_20270130T010203_R20270103T080910654321.bc",
            "/absolute/local",
            Path(
                "/absolute/local/AZROT-CK/2027/01/15/"
                "LIBERA_SPICE_AZROT-CK_V3-14-159_20270101T010203_20270130T010203_R20270103T080910654321.bc"
            ),
        ),
        (
            "/ignore/this/LIBERA_L1A_SC-POS-DECODED_V3-14-159_20270102T000000_20270103T000000_R20270103T080910123456.nc",
            "s3://my-archive-bucket",
            S3Path(
                "s3://my-archive-bucket/SC-POS-DECODED/2027/01/02/"
                "LIBERA_L1A_SC-POS-DECODED_V3-14-159_20270102T000000_20270103T000000_R20270103T080910123456.nc"
            ),
        ),
        (
            "/ignore/this/LIBERA_AUX_ADM-CAM_V3-14-159_R20270102T112233000000.nc",
            "s3://my-aux-bucket",
            S3Path("s3://my-aux-bucket/ADM-CAM/V3-14-159/LIBERA_AUX_ADM-CAM_V3-14-159_R20270102T112233000000.nc"),
        ),
        (
            "/ignore/this/LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json",
            "s3://my-dropbox-bucket",
            S3Path("s3://my-dropbox-bucket/INPUT/2027/01/02/LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json"),
        ),
    ],
)
def test_generate_prefixed_path(filename, parent_path, expected_path):
    """Test generating archive prefixes for filenames"""
    assert (
        filenaming.AbstractValidFilename.from_file_path(filename).generate_prefixed_path(parent_path) == expected_path
    )


@pytest.mark.parametrize(
    "filename",
    [
        "/some/fake/path/P1590011SOMESCIENCEAAA99030231459001.PDS",
        Path("/fake-path/P1590011SOMESCIENCEAAA99030231459001.PDS"),
        "s3://fake-bucket/P1590011SOMESCIENCEAAA99030231459001.PDS",
        S3Path("s3://fake-bucket/P1590011SOMESCIENCEAAA99030231459001.PDS"),
        "~/X1590011SOMESCIENCEAAA99030231459001.PDR",
        "P1590011SOMESCIENCEAAA99030231459001.PDS.XFR",
    ],
)
def test_L0Filename(filename):
    """Test L0Filename class"""
    filenaming.L0Filename(filename)


@pytest.mark.parametrize(
    ("filename", "basepath", "parts"),
    [
        (
            "P1590011SOMESCIENCEAAA99030231459001.PDS",
            None,
            dict(
                id_char="P",
                scid=159,
                first_apid=11,
                fill="SOMESCIENCEAAA",
                created_time=dt.datetime(1999, 1, 30, 23, 14, 59),
                numeric_id=0,
                file_number=1,
                extension="PDS",
                signal=None,
            ),
        ),
        (
            "/tmp/foo/X1590011SOMESCIENCEAAA99030231459001.PDR",
            "/tmp/foo",
            dict(
                id_char="X",
                scid=159,
                first_apid=11,
                fill="SOMESCIENCEAAA",
                created_time=dt.datetime(1999, 1, 30, 23, 14, 59),
                numeric_id=0,
                file_number=1,
                extension="PDR",
                signal=None,
            ),
        ),
        (
            "s3://bucket/P1590011SOMESCIENCEAAA99030231459001.PDS.XFR",
            "s3://bucket",
            dict(
                id_char="P",
                scid=159,
                first_apid=11,
                fill="SOMESCIENCEAAA",
                created_time=dt.datetime(1999, 1, 30, 23, 14, 59),
                numeric_id=0,
                file_number=1,
                extension="PDS",
                signal=".XFR",
            ),
        ),
    ],
)
def test_L0Filename_parts(filename, basepath, parts):
    """Test creating an L0 filename from parts"""
    fn = filenaming.L0Filename(filename)
    assert fn.filename_parts == SimpleNamespace(**parts)
    fn_from_parts = filenaming.L0Filename.from_filename_parts(basepath=basepath, **parts)
    assert fn_from_parts == fn
    assert fn_from_parts.path == fn.path
    assert fn_from_parts.filename_parts == fn.filename_parts


@pytest.mark.parametrize(
    "filename",
    [
        "/some/fake/path/LIBERA_SDC_1040_ccsds_2025_318_12_00_00",
        Path("/fake-path/LIBERA_SDC_1057_ccsds_2025_318_12_00_00"),
        "s3://fake-bucket/LIBERA_SDC_1036_ccsds_2025_346_12_00_00",
        S3Path("s3://fake-bucket/LIBERA_SDC_1040_ccsds_2025_318_12_00_00"),
        "LIBERA_SDC_11_ccsds_2025_001_00_00_00",
    ],
)
def test_LiberaGroundCcsdsFilename(filename):
    """Test LiberaGroundCcsdsFilename accepts demuxed ground names, each a file of its APID's L0 product."""
    fn = filenaming.LiberaGroundCcsdsFilename(filename)
    assert fn.data_product_id == LiberaApid(fn.apid).data_product_id


def test_LiberaGroundCcsdsFilename_captures_of_different_apids_are_different_products():
    """Two APIDs' captures of one bin share a key but not a product, so they are in different partitions.

    A WFOV science capture takes WFOV-SCI-PDS's longest file span, like the APID's EDOS PDS files.
    """
    rad = filenaming.LiberaGroundCcsdsFilename("LIBERA_SDC_1036_ccsds_2025_318_12_00_00")
    wfov = filenaming.LiberaGroundCcsdsFilename("LIBERA_SDC_1040_ccsds_2025_318_12_00_00")
    assert rad.partition_key == wfov.partition_key
    assert rad.data_product_id is DataProductIdentifier.l0_icie_rad_sample_pds
    assert wfov.data_product_id is DataProductIdentifier.l0_icie_wfov_sci_pds
    assert wfov.data_product_id.longest_file_span == dt.timedelta(hours=3)


def test_LiberaGroundCcsdsFilename_parts_and_archive_prefix():
    """Test round-trip from parts and the APID-scoped GroundCCSDS archive prefix."""
    filename = "LIBERA_SDC_1040_ccsds_2025_318_12_00_00"
    fn = filenaming.LiberaGroundCcsdsFilename(filename)
    parts = fn.filename_parts
    assert parts.apid == 1040
    assert parts.year == 2025
    assert parts.doy == 318
    assert parts.hour == 12
    assert parts.minute == 0
    assert parts.second == 0
    assert parts.bin_start == dt.datetime(2025, 11, 14, 12, 0, 0, tzinfo=dt.UTC)
    assert fn.archive_prefix == "GroundCCSDS/1040/2025/11/14"
    assert fn.apid == parts.apid
    assert fn.bin_start == parts.bin_start

    fn_from_parts = filenaming.LiberaGroundCcsdsFilename.from_filename_parts(
        apid=1040, year=2025, doy=318, hour=12, minute=0, second=0
    )
    assert fn_from_parts.path.name == filename
    assert fn_from_parts.archive_prefix == fn.archive_prefix


def test_LiberaGroundCcsdsFilename_archive_prefix_zero_pads_short_apid():
    """A sub-1000 APID pads to four digits so the archive sorts consistently."""
    fn = filenaming.LiberaGroundCcsdsFilename("LIBERA_SDC_11_ccsds_2025_318_12_00_00")
    assert fn.apid == 11
    assert fn.archive_prefix == "GroundCCSDS/0011/2025/11/14"


@pytest.mark.parametrize(
    "filename",
    [
        "/some/fake/path/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
        Path("/fake-path/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"),
        "s3://fake-bucket/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
        S3Path("s3://fake-bucket/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"),
        "~/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
        "LIBERA_L1B_RAD-4CH_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
        "/some/fake/path/LIBERA_L2_CF-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
        Path("/fake-path/LIBERA_L2_CF-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"),
        "s3://fake-bucket/LIBERA_L2_CF-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
        S3Path(
            "s3://fake-bucket/LIBERA_L2_UNF-RAD-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"
        ),
        "~/LIBERA_L2_TOA-FLUX-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
        "LIBERA_L2_COMP-FLUX_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
        # Release candidate version
        "LIBERA_L2_COMP-FLUX_V3-14-159RC1_20270102T112233_20270102T122233_R20270103T080910123456.nc",
        # SPICE filenames
        "/some/fake/path/LIBERA_SPICE_JPSS-SPK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bsp",
        Path("/fake-path/LIBERA_SPICE_JPSS-CK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bc"),
        "s3://fake-bucket/LIBERA_SPICE_ELSCAN-CK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bc",
        S3Path(
            "s3://fake-bucket/LIBERA_SPICE_AZROT-CK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bc"
        ),
    ],
)
def test_LiberaDataProductFilename(filename):
    """Test LiberaDataProductFilename class"""
    filenaming.LiberaDataProductFilename(filename)


@pytest.mark.parametrize(
    ("filename", "match"),
    [
        # HDF5 is not a data product extension
        (
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.h5",
            "failed validation against regex pattern",
        ),
        # Second-resolution revision
        (
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R27002112233.nc",
            "failed validation against regex pattern",
        ),
        # Microsecond revision with seven fractional digits
        (
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T0809101234567.nc",
            "failed validation against regex pattern",
        ),
        # Microsecond revision without the T separator
        (
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103080910123456.nc",
            "failed validation against regex pattern",
        ),
        # Revision without the R prefix
        (
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_20270103T080910123456.nc",
            "failed validation against regex pattern",
        ),
        # Unknown product
        (
            "LIBERA_L1B_NOT-A-PRODUCT_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            "failed validation against regex pattern",
        ),
        # Revision in month 13
        (
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20271303T080910123456.nc",
            "is not a real UTC time",
        ),
        # utc_end on February 30
        (
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270230T122233_R20270103T080910123456.nc",
            "is not a real UTC time",
        ),
    ],
)
def test_LiberaDataProductFilename_invalid(filename, match):
    """Test that malformed data product filenames are rejected"""
    with pytest.raises(ValueError, match=match):
        filenaming.LiberaDataProductFilename(filename)


def test_LiberaDataProductFilename_impossible_date_leaves_path_unchanged():
    """Test that assigning a name with an impossible revision raises and keeps the original path"""
    original = "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"
    fn = filenaming.LiberaDataProductFilename(original)
    with pytest.raises(ValueError, match="is not a real UTC time"):
        fn.path = "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20271303T080910123456.nc"
    assert fn.path.name == original


@pytest.mark.parametrize(
    ("filename", "basepath", "parts"),
    [
        (
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            None,
            dict(
                data_level=DataLevel.L1B,
                product_name=DataProductIdentifier.l1b_cam,
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                version="3.14.159",
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
                extension="nc",
            ),
        ),
        (
            "/tmp/foo/LIBERA_L1B_RAD-4CH_V3-14-159_20250102T112233_20250102T122233_R20270103T080910123456.nc",
            "/tmp/foo",
            dict(
                data_level=DataLevel.L1B,
                product_name=DataProductIdentifier.l1b_rad,
                utc_start=dt.datetime(2025, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2025, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                version="3.14.159",
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
                extension="nc",
            ),
        ),
        (
            "s3://bucket/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            "s3://bucket/",
            dict(
                data_level=DataLevel.L1B,
                product_name=DataProductIdentifier.l1b_cam,
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                version="3.14.159",
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
                extension="nc",
            ),
        ),
        (
            "LIBERA_L2_CF-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            None,
            dict(
                data_level=DataLevel.L2,
                product_name=DataProductIdentifier.l2_cf_cam,
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                version="3.14.159",
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
                extension="nc",
            ),
        ),
        (
            "/tmp/foo/LIBERA_L2_TOA-FLUX-CAM_V3-14-159_20250102T112233_20250102T122233_R20270103T080910123456.nc",
            "/tmp/foo",
            dict(
                data_level=DataLevel.L2,
                product_name=DataProductIdentifier.l2_toa_flux_cam,
                utc_start=dt.datetime(2025, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2025, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                version="V3-14-159",
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
                extension="nc",
            ),
        ),
        (
            "s3://bucket/LIBERA_L2_CF-CAM_V3-14-159RC1_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            "s3://bucket/",
            dict(
                data_level=DataLevel.L2,
                product_name=DataProductIdentifier.l2_cf_cam,
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                version="3.14.159RC1",  # Release candidate version
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
                extension="nc",
            ),
        ),
        # SPICE filename test cases
        (
            "/some/foobar/path/LIBERA_SPICE_JPSS-SPK_V3-14-159RC1_20270102T112233_20270102T122233_R20270103T080910654321.bsp",
            "/some/foobar/path",
            dict(
                data_level=DataLevel.SPICE,
                product_name=DataProductIdentifier.spice_jpss_spk,
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                version="3.14.159RC1",  # Release candidate
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 654321, tzinfo=dt.UTC),
                extension="bsp",
            ),
        ),
        (
            "s3://bucket/LIBERA_SPICE_JPSS-CK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bc",
            "s3://bucket",
            dict(
                data_level=DataLevel.SPICE,
                product_name=DataProductIdentifier.spice_jpss_ck,
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                version="V3-14-159",
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 654321, tzinfo=dt.UTC),
                extension="bc",
            ),
        ),
        (
            "LIBERA_SPICE_AZROT-CK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bc",
            None,
            dict(
                data_level=DataLevel.SPICE,
                product_name=DataProductIdentifier.spice_az_ck,
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                version="3.14.159",
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 654321, tzinfo=dt.UTC),
                extension="bc",
            ),
        ),
    ],
)
def test_LiberaDataProductFilename_parts(filename, basepath, parts):
    """Test creating a LiberaDataProductFilename from parts"""
    fn = filenaming.LiberaDataProductFilename(filename)
    fn_from_parts = filenaming.LiberaDataProductFilename.from_filename_parts(basepath=basepath, **parts)
    assert fn_from_parts == fn
    assert fn_from_parts.path == fn.path
    assert fn_from_parts.filename_parts == fn.filename_parts


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (
            dict(
                data_level="SPICE",
                product_name="JPSS-SPK",
                version="1.2.3",
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 654321, tzinfo=dt.UTC),
            ),
            "LIBERA_SPICE_JPSS-SPK_V1-2-3_20270102T112233_20270102T122233_R20270103T080910654321.bsp",
        ),
        (
            dict(
                data_level="SPICE",
                product_name="JPSS-CK",
                version="V1-2-3",
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 654321, tzinfo=dt.UTC),
            ),
            "LIBERA_SPICE_JPSS-CK_V1-2-3_20270102T112233_20270102T122233_R20270103T080910654321.bc",
        ),
        (
            dict(
                data_level="L1B",
                product_name="RAD-4CH",
                version="V1-2-3",
                utc_start=dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
                utc_end=dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
                revision=dt.datetime(2027, 1, 3, 8, 9, 10, 654321, tzinfo=dt.UTC),
            ),
            "LIBERA_L1B_RAD-4CH_V1-2-3_20270102T112233_20270102T122233_R20270103T080910654321.nc",
        ),
    ],
)
def test_LiberaDataProductFilename_from_filename_parts(parts, expected):
    """Test creating filenames from parts"""
    fn = filenaming.LiberaDataProductFilename.from_filename_parts(**parts)
    assert str(fn.path) == expected


def test_round_trip_filename_parts():
    """Test that parts passed to from_filename_parts come back out of filename_parts with the right types"""
    fn = filenaming.LiberaDataProductFilename.from_filename_parts(
        product_name=DataProductIdentifier.l1b_rad,
        version="3.14.159rc1",
        utc_start=dt.datetime(2027, 1, 2, 11, 22, 33),  # naive, assumed UTC
        utc_end=dt.datetime(2027, 1, 2, 12, 22, 33),
        revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
    )
    parts = fn.filename_parts
    assert parts.data_level == "L1B"
    assert parts.product_name == "RAD-4CH"
    assert parts.version == "V3-14-159RC1"
    assert parts.utc_start == dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC)
    assert parts.utc_end == dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC)
    assert parts.revision == dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC)
    assert parts.extension == "nc"
    assert fn.data_product_id == DataProductIdentifier.l1b_rad


def test_revision_default_is_current_time_per_call():
    """Test that omitting the revision uses the current time at each call, to the microsecond"""
    kwargs = dict(
        product_name="CAM",
        version="V1-0-0",
        utc_start=dt.datetime(2027, 1, 2, tzinfo=dt.UTC),
        utc_end=dt.datetime(2027, 1, 3, tzinfo=dt.UTC),
    )
    # Two calls within the same second
    first_now = dt.datetime(2027, 1, 3, 8, 9, 10, 1, tzinfo=dt.UTC)
    second_now = dt.datetime(2027, 1, 3, 8, 9, 10, 2, tzinfo=dt.UTC)
    with mock.patch.object(filenaming, "datetime", mock.Mock(wraps=dt.datetime)) as mock_datetime:
        mock_datetime.now.side_effect = [first_now, second_now]
        first = filenaming.LiberaDataProductFilename.from_filename_parts(**kwargs)
        second = filenaming.LiberaDataProductFilename.from_filename_parts(**kwargs)

    assert first.filename_parts.revision == first_now
    assert second.filename_parts.revision == second_now
    assert first.path.name.endswith("_R20270103T080910000001.nc")
    assert first != second


@pytest.mark.parametrize(
    ("revision", "expected"),
    [
        ("R20250105T112233123456", dt.datetime(2025, 1, 5, 11, 22, 33, 123456, tzinfo=dt.UTC)),
    ],
)
def test_revision_parses_to_utc_datetime(revision, expected):
    """Test that the revision parses to the creation time as a timezone-aware UTC datetime"""
    fn = filenaming.LiberaDataProductFilename(f"LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_{revision}.nc")
    assert fn.filename_parts.revision == expected


@pytest.mark.parametrize(
    "filename",
    [
        "/some/fake/path/LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json",
        Path("/fake-path/LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json"),
        "s3://fake-bucket/LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json",
        S3Path("s3://fake-bucket/LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json"),
        "~/LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json",
    ],
)
def test_ManifestFilename(filename):
    """Test ManifestFilename"""
    _ = filenaming.ManifestFilename(filename)


@pytest.mark.parametrize(
    "filename",
    [
        "LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json.bak",
        "LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json.gz",
        "LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.jsonx",
    ],
)
def test_ManifestFilename_rejects_trailing_characters(filename):
    """The whole basename must match; a valid manifest name followed by more characters is rejected"""
    with pytest.raises(ValueError, match="failed validation against regex pattern"):
        filenaming.ManifestFilename(filename)


@pytest.mark.parametrize(
    ("filename", "basepath", "parts"),
    [
        (
            "/some/fake/path/LIBERA_INPUT_MANIFEST_01MBBXN2589RSGT2NZKDS6QM3F.json",
            "/some/fake/path",
            dict(
                manifest_type=ManifestType.INPUT,
                ulid_code=ULID.from_str("01MBBXN2589RSGT2NZKDS6QM3F"),
            ),
        ),
        (
            "s3://some/fake/path/LIBERA_OUTPUT_MANIFEST_01MBBXN2589RSGT2NZKDS6QM3F.json",
            "s3://some/fake/path",
            dict(
                manifest_type=ManifestType.OUTPUT,
                ulid_code=ULID.from_str("01MBBXN2589RSGT2NZKDS6QM3F"),
            ),
        ),
        (
            "LIBERA_INPUT_MANIFEST_01MBBXN2589RSGT2NZKDS6QM3F.json",
            None,
            dict(
                manifest_type=ManifestType.INPUT,
                ulid_code=ULID.from_str("01MBBXN2589RSGT2NZKDS6QM3F"),
            ),
        ),
    ],
)
def test_ManifestFilename_parts(filename, basepath, parts):
    """Test ManifestFilename from parts"""
    fn = filenaming.ManifestFilename(filename)
    assert fn.filename_parts == SimpleNamespace(**parts)
    fn_from_parts = filenaming.ManifestFilename.from_filename_parts(basepath=basepath, **parts)
    assert fn_from_parts == fn
    assert fn_from_parts.path.name == fn.path.name
    assert fn_from_parts.filename_parts == fn.filename_parts


def test_missing_required_parts_argument():
    """Test that we get a TypeError when passing incomplete set of parts to from_filename_parts"""
    with pytest.raises(TypeError):
        filenaming.ManifestFilename.from_filename_parts(manifest_type=ManifestType.INPUT)


def test_changing_path():
    """Test ability to mess with a filename object's path"""
    name = "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"
    p = filenaming.LiberaDataProductFilename(name)
    # Add an S3 prefix
    p.path = S3Path("s3://bucket") / p.path
    assert isinstance(p.path, S3Path)
    # Change prefix to local
    p.path = Path("/tmp/path") / p.path.name
    assert isinstance(p.path, Path)
    # Remove basepath altogether
    p.path = p.path.name
    assert isinstance(p.path, Path)
    # Check that providing a bad value for a basepath doesn't pollute the instance's valid path
    with pytest.raises(ValueError, match="failed validation against regex pattern"):
        p.path = "/bad/prefix" + p.path.name  # The missing / will make this fail regex validation
    assert p.path.name == name


@pytest.mark.parametrize(
    ("mock_version", "version_string"), [("3.1.4", "V3-1-4"), ("1.2.3rc0", "V1-2-3RC0"), ("foo.bar", ValueError())]
)
@mock.patch("libera_utils.io.filenaming.metadata")
def test_get_current_version_str(mock_metadata, mock_version, version_string):
    """Test getting the current version string for writing a new filename"""
    mock_metadata.version.return_value = mock_version
    if isinstance(version_string, Exception):
        with pytest.raises(version_string.__class__):
            filenaming.get_current_version_str("irrelevant_since_metadata_is_mocked")
    else:
        assert filenaming.get_current_version_str("irrelevant_since_metadata_is_mocked") == version_string


def test_check_version_number_format():
    """Test version number format checking utility function"""
    # Valid versions
    assert filenaming.check_version_number_format("V1-0-0")
    assert filenaming.check_version_number_format("V12-34-56RC1")

    assert not filenaming.check_version_number_format("2.3.4")  # Semantic versioning fails
    assert not filenaming.check_version_number_format("V1.0.0")  # Dots instead of dashes
    assert not filenaming.check_version_number_format("Version1-0-0")  # Missing 'V' prefix
    assert not filenaming.check_version_number_format("V1-0")  # Too few components


def test_format_from_semantic_version():
    """Test formatting a semantic version string into the filenaming format"""
    assert filenaming.format_from_semantic_version("1.0.0") == "V1-0-0"
    assert filenaming.format_from_semantic_version("2.3.4rc1") == "V2-3-4RC1"
    assert filenaming.format_from_semantic_version("10.20.30") == "V10-20-30"

    # Add a patch 0 if not provided
    assert filenaming.format_from_semantic_version("1.0") == "V1-0-0"

    with pytest.raises(ValueError, match="Invalid semantic version string"):
        filenaming.format_from_semantic_version("v1-0-0")  # Not semantic versioning

    with pytest.raises(ValueError, match="Invalid semantic version string"):
        filenaming.format_from_semantic_version("foo.bar.baz")  # Not numeric values


def test_working_with_mocked_s3_paths(create_mock_bucket):
    """Test using our filenaming classes with mocked S3 objects"""
    bucket = create_mock_bucket()
    basepath = S3Path(f"s3://{bucket.name}/test-path")
    fn = filenaming.L0Filename.from_filename_parts(
        basepath=basepath,
        id_char="P",
        scid=987,
        first_apid=11,
        fill="FAKE",
        created_time=dt.datetime.now(dt.UTC),
        numeric_id=1,
        file_number=1,
        extension="PDS",
    )
    assert isinstance(fn.path, S3Path)


@pytest.mark.parametrize(
    ("utc_start", "utc_end", "expected_date", "should_warn"),
    [
        # Normal case - same day, 1 hour difference, no warning
        (
            dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
            dt.datetime(2027, 1, 2, 12, 22, 33, tzinfo=dt.UTC),
            dt.date(2027, 1, 2),
            False,
        ),
        # Edge case - exactly 24 hours, no warning
        (
            dt.datetime(2027, 1, 2, 0, 0, 0),
            dt.datetime(2027, 1, 3, 0, 0, 0),
            dt.date(2027, 1, 2),
            False,
        ),
        # Crossing midnight - 12 hours, no warning
        (
            dt.datetime(2027, 1, 2, 18, 0, 0),
            dt.datetime(2027, 1, 3, 6, 0, 0),
            dt.date(2027, 1, 3),
            False,
        ),
        # More than 24 hours - should warn
        (
            dt.datetime(2027, 1, 2, 0, 0, 0),
            dt.datetime(2027, 1, 3, 0, 0, 1),
            dt.date(2027, 1, 2),
            True,
        ),
        # Much longer range - should warn, midpoint calculation
        (
            dt.datetime(2027, 1, 1, 12, 0, 0),
            dt.datetime(2027, 1, 5, 12, 0, 0),
            dt.date(2027, 1, 3),
            True,
        ),
    ],
)
def test_applicable_date(utc_start, utc_end, expected_date, should_warn):
    """Test the applicable_date property with various time ranges"""
    filename = filenaming.LiberaDataProductFilename.from_filename_parts(
        product_name="CAM",
        version="V3-14-159",
        utc_start=utc_start,
        utc_end=utc_end,
        revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
    )

    if should_warn:
        with pytest.warns(UserWarning, match="Time range for filename spans more than 24 hours"):
            result = filename.applicable_date
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Turn warnings into errors to ensure no warning is issued
            result = filename.applicable_date

    assert result == expected_date


def test_applicable_date_midpoint_calculation():
    """Test that applicable_date correctly calculates the midpoint"""
    # Test specific midpoint calculation
    utc_start = dt.datetime(2027, 6, 15, 6, 0, 0)
    utc_end = dt.datetime(2027, 6, 15, 18, 0, 0)  # 12 hours later
    expected_midpoint = dt.date(2027, 6, 15)  # Should be same day

    filename = filenaming.LiberaDataProductFilename.from_filename_parts(
        data_level="L2",
        product_name="CF-CAM",
        version="V1-0-0",
        utc_start=utc_start,
        utc_end=utc_end,
        revision=dt.datetime(2027, 6, 15, 12, 0, 0),
        extension="nc",
    )

    assert filename.applicable_date == expected_midpoint


@pytest.mark.parametrize(
    ("data_level", "product_name"),
    [("L1A", "NOM-HK-SWC-365NM-TRIMMED"), ("CAL", "SWC-365NM")],
)
def test_calibration_event_files_are_dated_by_their_start_day(data_level, product_name):
    """A TRIMMED or CAL event crossing midnight is dated and archived on the UTC day it started."""
    filename = filenaming.LiberaDataProductFilename.from_filename_parts(
        data_level=data_level,
        product_name=product_name,
        version="V1-0-0",
        utc_start=dt.datetime(2027, 1, 2, 23, 50, 0, tzinfo=dt.UTC),
        utc_end=dt.datetime(2027, 1, 3, 0, 20, 0, tzinfo=dt.UTC),
        revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
    )

    assert filename.applicable_date == dt.date(2027, 1, 2)
    assert filename.archive_prefix == f"{product_name}/2027/01/02"


def test_calibration_event_file_longer_than_a_day_does_not_warn():
    """An event file is dated by its start whatever its length, so its span is not a warning."""
    filename = filenaming.LiberaDataProductFilename.from_filename_parts(
        data_level="CAL",
        product_name="LUNAR-SOUTH-POLE",
        version="V1-0-0",
        utc_start=dt.datetime(2027, 1, 2, 12, 0, 0, tzinfo=dt.UTC),
        utc_end=dt.datetime(2027, 1, 4, 0, 0, 0, tzinfo=dt.UTC),
        revision=dt.datetime(2027, 1, 4, 8, 9, 10, 123456, tzinfo=dt.UTC),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert filename.applicable_date == dt.date(2027, 1, 2)


def test_trimmed_filename_start_is_the_event_partition_key():
    """The event's partition key is its UTC start time, to the second, read back from the TRIMMED filename."""
    name = "LIBERA_L1A_NOM-HK-SWC-365NM-TRIMMED_V1-0-0_20270102T235012_20270103T002034_R20270103T080910123456.nc"
    filename = filenaming.LiberaDataProductFilename(name)

    assert filename.data_product_id is DataProductIdentifier.l1a_icie_nom_hk_swc_365nm_trimmed
    assert filename.filename_parts.utc_start == dt.datetime(2027, 1, 2, 23, 50, 12, tzinfo=dt.UTC)


def test_applicable_date_warning_message():
    """Test that the warning message is correctly formatted"""
    filename = filenaming.LiberaDataProductFilename.from_filename_parts(
        data_level="SPICE",
        product_name="JPSS-SPK",
        version="V1-0-0",
        utc_start=dt.datetime(2027, 1, 1, 0, 0, 0),
        utc_end=dt.datetime(2027, 1, 3, 0, 0, 0),  # 48 hours
        revision=dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC),
    )

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _ = filename.applicable_date

        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        assert "Time range for filename spans more than 24 hours" in str(w[0].message)


@pytest.mark.parametrize(
    ("filename", "expected_ummg_filename"),
    [
        (
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.cmr.json",
        ),
        (
            "/tmp/foo/LIBERA_L2_CF-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc",
            "/tmp/foo/LIBERA_L2_CF-CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.cmr.json",
        ),
        (
            "s3://bucket/LIBERA_SPICE_JPSS-SPK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.bsp",
            "s3://bucket/LIBERA_SPICE_JPSS-SPK_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.cmr.json",
        ),
    ],
)
def test_ummg_metadata_filename(filename, expected_ummg_filename):
    """Test that the UMM-G filename property returns the correct filename"""
    fn = filenaming.LiberaDataProductFilename(filename)
    ummg_fn = fn.ummg_metadata_filename

    assert str(ummg_fn) == expected_ummg_filename
    assert isinstance(ummg_fn, type(fn.path))
    assert ummg_fn.parent == fn.path.parent
    assert ummg_fn.suffixes == [".cmr", ".json"]

    # The two regexes share a body but accept disjoint extensions
    assert filenaming.LIBERA_METADATA_PRODUCT_REGEX.match(ummg_fn.name)
    assert not filenaming.LIBERA_METADATA_PRODUCT_REGEX.match(fn.path.name)
    assert not filenaming.LIBERA_DATA_PRODUCT_REGEX.match(ummg_fn.name)
    with pytest.raises(ValueError, match="failed validation against regex pattern"):
        filenaming.LiberaDataProductFilename(ummg_fn)


def _make_mock_path(data_name: str, ummg_name: str) -> mock.MagicMock:
    """Return a mock _path whose with_suffix() yields a controlled UMM-G path name.

    Parameters
    ----------
    data_name : str
        The filename string the mock reports as its .name (the data file side).
    ummg_name : str
        The filename string the mock's with_suffix() return value reports as its .name.
    """
    mock_ummg = mock.MagicMock()
    mock_ummg.name = ummg_name
    mock_data = mock.MagicMock()
    mock_data.name = data_name
    mock_data.with_suffix.return_value = mock_ummg
    return mock_data


# A valid L1B data product filename used as the base for ummg_metadata_filename error tests
_VALID_L1B_NC = "LIBERA_L1B_RAD-4CH_V0-5-0_20251120T175950_20251120T180950_R20270103T080910123456.nc"


@pytest.mark.parametrize(
    "bad_ummg_name",
    [
        # Extension is .json only — the required .cmr part is missing
        "LIBERA_L1B_RAD-4CH_V0-5-0_20251120T175950_20251120T180950_R20270103T080910123456.json",
        # Extension has a typo: .jsno instead of .json
        "LIBERA_L1B_RAD-4CH_V0-5-0_20251120T175950_20251120T180950_R20270103T080910123456.cmr.jsno",
    ],
)
def test_ummg_metadata_filename_invalid_extension(bad_ummg_name):
    """Test that ummg_metadata_filename raises ValueError when the derived CMR filename fails regex validation."""
    fn = filenaming.LiberaDataProductFilename(_VALID_L1B_NC)
    fn._path = _make_mock_path(_VALID_L1B_NC, bad_ummg_name)
    with pytest.raises(ValueError, match="failed validation against regex pattern"):
        fn.ummg_metadata_filename


def test_ummg_metadata_filename_stem_mismatch():
    """Test that ummg_metadata_filename raises ValueError when the UMM-G filename stem doesn't match its data file."""
    fn = filenaming.LiberaDataProductFilename(_VALID_L1B_NC)
    # Structurally valid CMR filename, but product name (CAM) differs from the data file (RAD-4CH)
    mismatched_ummg_name = "LIBERA_L1B_CAM_V0-5-0_20251120T175950_20251120T180950_R20270103T080910123456.cmr.json"
    fn._path = _make_mock_path(_VALID_L1B_NC, mismatched_ummg_name)
    with pytest.raises(ValueError, match="does not match its data file path"):
        fn.ummg_metadata_filename


@pytest.mark.parametrize(
    "basename",
    [
        "LIBERA_SDC_1040_ccsds_2025_000_00_00_00",  # DOY below range
        "LIBERA_SDC_1040_ccsds_2025_999_00_00_00",  # DOY above range
        "LIBERA_SDC_1040_ccsds_2025_367_00_00_00",  # DOY above range
        "LIBERA_SDC_1040_ccsds_2025_001_24_00_00",  # hour out of range
        "LIBERA_SDC_1040_ccsds_2025_001_00_60_00",  # minute out of range
        "LIBERA_SDC_1040_ccsds_2025_001_00_00_60",  # second out of range
        "LIBERA_SDC_1040_ccsds_2025_001_99_99_99",
        "LIBERA_SDC_10400_ccsds_2025_001_00_00_00",  # APID of five digits
        "ccsds_2025_001_00_00_00",  # pre-demux naming, no APID
        "LIBERA_SDC_ccsds_2025_001_00_00_00",  # APID field missing
        "LIBERA_SDC_1040_ccsds_2025_001_00_00_00.bin",  # extension not part of the convention
    ],
)
def test_LiberaGroundCcsdsFilename_rejects_names_not_in_its_form(basename):
    """A name not in the capture form is rejected by the class, and from_file_path tries every other form"""
    with pytest.raises(ValueError, match="failed validation against regex pattern"):
        filenaming.LiberaGroundCcsdsFilename(basename)

    with pytest.raises(ValueError, match="Unable to create a valid filename"):
        filenaming.AbstractValidFilename.from_file_path(basename)


@pytest.mark.parametrize(
    ("basename", "message"),
    [
        ("LIBERA_SDC_1040_ccsds_2025_366_00_00_00", "Day of year 366 does not exist in 2025"),
        ("LIBERA_SDC_0_ccsds_2025_001_00_00_00", "APID 0 is not a Libera APID"),
        ("LIBERA_SDC_2047_ccsds_2025_001_00_00_00", "APID 2047 is not a Libera APID"),
        ("LIBERA_SDC_9999_ccsds_2025_001_00_00_00", "APID 9999 is not a Libera APID"),
        ("LIBERA_SDC_1040_ccsds_2025_318_13_16_34", "is not the start of a two-hour bin.*Rename the file"),
    ],
)
def test_LiberaGroundCcsdsFilename_rejects_a_field_with_its_own_message(basename, message):
    """A name in the capture form with a field the class rejects fails at construction with a message saying what to
    fix, and from_file_path gives that message rather than a generic one.

    A name that constructs but blows up later passes ingest validation and only fails at staging, when the archive
    prefix is computed. A demuxed capture given its raw SSIM capture's write time, such as 13_16_34, gets the rename
    instruction.
    """
    with pytest.raises(ValueError, match=message):
        filenaming.LiberaGroundCcsdsFilename(basename)

    with pytest.raises(ValueError, match=message):
        filenaming.AbstractValidFilename.from_file_path(basename)


def test_LiberaGroundCcsdsFilename_accepts_leap_day_366():
    """DOY 366 is valid in a leap year."""
    fn = filenaming.LiberaGroundCcsdsFilename("LIBERA_SDC_1040_ccsds_2024_366_00_00_00")
    assert fn.archive_prefix == "GroundCCSDS/1040/2024/12/31"


# --- Hashing and equality -------------------------------------------------------------------------------------------


def test_hash_and_equality_data_product():
    """Test that data product filenames are hashable and compare equal when their paths are equal"""
    name = "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"
    a = filenaming.LiberaDataProductFilename(f"/some/dir/{name}")
    b = filenaming.LiberaDataProductFilename(Path("/some/dir") / name)

    assert a == b
    assert hash(a) == hash(b)
    assert hash(a) == hash(a.path)
    assert len({a, b}) == 1
    assert {a: "value"}[b] == "value"

    # Same basename in a different directory or bucket is a different file
    local_other_dir = filenaming.LiberaDataProductFilename(f"/other/dir/{name}")
    in_s3 = filenaming.LiberaDataProductFilename(f"s3://bucket/some/dir/{name}")
    assert a != local_other_dir
    assert a != in_s3
    assert len({a, local_other_dir, in_s3}) == 3

    # Same directory, different revision
    other_revision = filenaming.LiberaDataProductFilename(
        "/some/dir/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910654321.nc"
    )
    assert a != other_revision
    assert len({a, other_revision}) == 2


def test_hash_and_equality_other_filename_types():
    """Test that L0 and manifest filenames are hashable too, and that different classes never compare equal"""
    l0_a = filenaming.L0Filename("/dir/P1590011SOMESCIENCEAAA99030231459001.PDS")
    l0_b = filenaming.L0Filename("/dir/P1590011SOMESCIENCEAAA99030231459001.PDS")
    manifest_a = filenaming.ManifestFilename("/dir/LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json")
    manifest_b = filenaming.ManifestFilename("/dir/LIBERA_INPUT_MANIFEST_01MBAK5DC06HX46P3PG0M6HJR0.json")
    product = filenaming.LiberaDataProductFilename(
        "/dir/LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"
    )

    assert l0_a == l0_b
    assert hash(l0_a) == hash(l0_b)
    assert manifest_a == manifest_b
    assert hash(manifest_a) == hash(manifest_b)
    assert len({l0_a, l0_b, manifest_a, manifest_b, product}) == 3
    assert l0_a != manifest_a
    assert l0_a != product
    assert manifest_a != product


def test_equality_with_non_filename_objects():
    """Test that comparing a filename with something that is not a filename is False rather than an error"""
    fn = filenaming.LiberaDataProductFilename(
        "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"
    )
    assert fn != str(fn.path)
    assert fn != fn.path
    assert fn is not None
    assert (fn == None) is False  # noqa: E711 - exercising __eq__ with None explicitly
    assert (fn != None) is True  # noqa: E711
    assert fn != 42


def test_hash_changes_when_path_is_reassigned():
    """Test that the hash follows the path, so an instance must not be mutated while it is a set member"""
    fn = filenaming.LiberaDataProductFilename(
        "LIBERA_L1B_CAM_V3-14-159_20270102T112233_20270102T122233_R20270103T080910123456.nc"
    )
    before = hash(fn)
    fn.path = Path("/tmp/elsewhere") / fn.path.name
    assert hash(fn) != before
    assert hash(fn) == hash(fn.path)


@pytest.mark.parametrize(
    "filename",
    [
        "/some/fake/path/LIBERA_AUX_ADM-CAM_V3-14-159_R20270102T112233000000.nc",
        Path("/fake-path/LIBERA_AUX_ADM-CAM_V3-14-159_R20270102T112233000000.nc"),
        "s3://fake-bucket/LIBERA_AUX_ADM-IMAGER_V3-14-159RC1_R20270102T112233000000.nc",
        S3Path("s3://fake-bucket/LIBERA_AUX_ADM-IMAGER_V3-14-159_R20270102T112233000000.nc"),
    ],
)
def test_LiberaVersionPartitionedDataProductFilename(filename):
    """A version-partitioned product filename parses, with no applicable date and its product's data level"""
    fn = filenaming.LiberaVersionPartitionedDataProductFilename(filename)
    assert fn.data_product_id.partition_scheme is PartitionScheme.VERSION
    assert not hasattr(fn, "applicable_date")
    assert fn.filename_parts.data_level == "AUX"
    assert fn.filename_parts.revision == dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC)


@pytest.mark.parametrize(
    "product_id",
    [dpi for dpi in DataProductIdentifier if dpi.partition_scheme in (PartitionScheme.DAILY, PartitionScheme.EVENT)],
)
def test_LiberaVersionPartitionedDataProductFilename_rejects_daily_filenames(product_id):
    """No daily or event filename parses as a version-partitioned filename"""
    daily = filenaming.LiberaDataProductFilename.from_filename_parts(
        product_name=product_id,
        version="V1-2-3",
        utc_start=dt.datetime(2027, 1, 2, tzinfo=dt.UTC),
        utc_end=dt.datetime(2027, 1, 3, tzinfo=dt.UTC),
    )
    with pytest.raises(ValueError, match="failed validation against regex pattern"):
        filenaming.LiberaVersionPartitionedDataProductFilename(daily.path)
    assert isinstance(filenaming.AbstractValidFilename.from_file_path(daily.path), filenaming.LiberaDataProductFilename)


# The name form of the zip each zipped ancillary product is ingested in, as error messages give it.
ZIPPED_FORMS = {
    DataProductIdentifier.anc_modis_igbp: "MODIS-IGBP_<collection>_<data YYYY>_<revision>.zip",
    DataProductIdentifier.anc_nsidc_land_ocean_mask: "NSIDC-LAND-OCEAN-MASK_<version>_<revision>.zip",
}


@pytest.mark.parametrize(
    "product_id",
    [
        dpi
        for dpi in DataProductIdentifier
        if dpi.partition_scheme is PartitionScheme.VERSION or dpi in filenaming.ANCILLARY_ZIPPED_MEMBER_CLASSES
    ],
)
def test_LiberaDataProductFilename_rejects_version_partitioned_and_zipped_products(product_id):
    """A product that has no file per day cannot be named in the daily form, and the error says what to use.

    An ADM applies over a long period and is stored by version; IGBP and the land/ocean mask are ingested only as
    zips. If one were accepted under a daily name it would be archived under a date and never found where its
    readers look, so the name is refused where it is made, with a message that tells the person which form to use:
    the zip for IGBP or the mask, or ``LiberaVersionPartitionedDataProductFilename`` for a Libera product.

    For every such product, a daily-form name is built three ways: from a string, from its parts with
    ``from_filename_parts``, and through ``AbstractValidFilename.from_file_path``. Each must raise ``ValueError``
    with the same message naming the right form.
    """
    filename = (
        f"LIBERA_{product_id.data_level}_{product_id}_V1-2-3_20270102T000000_20270103T000000_R20270102T112233000000.nc"
    )
    if product_id in filenaming.ANCILLARY_ZIPPED_MEMBER_CLASSES:
        expected = f"is ingested only as a zip.*name the zip {re.escape(ZIPPED_FORMS[product_id])}"
    else:
        expected = "has partition scheme VERSION.*Name it with LiberaVersionPartitionedDataProductFilename"
    with pytest.raises(ValueError, match=expected):
        filenaming.LiberaDataProductFilename(filename)
    with pytest.raises(ValueError, match=expected):
        filenaming.LiberaDataProductFilename.from_filename_parts(
            product_name=product_id,
            version="V1-2-3",
            utc_start=dt.datetime(2027, 1, 2, tzinfo=dt.UTC),
            utc_end=dt.datetime(2027, 1, 3, tzinfo=dt.UTC),
        )
    with pytest.raises(ValueError, match=expected):
        filenaming.AbstractValidFilename.from_file_path(filename)


@pytest.mark.parametrize(
    "filename",
    [
        "LIBERA_L1B_RAD-4CH_V1-2-3_R20270102T112233000000.nc",
        "LIBERA_L2_CF-CAM_V1-2-3_R20270102T112233000000.nc",
    ],
)
def test_LiberaVersionPartitionedDataProductFilename_rejects_daily_products(filename):
    """A daily product named in the version-partitioned form is rejected where it is constructed"""
    with pytest.raises(ValueError, match="has partition scheme DAILY.*Name it with LiberaDataProductFilename"):
        filenaming.LiberaVersionPartitionedDataProductFilename(filename)
    with pytest.raises(ValueError, match="has partition scheme DAILY.*Name it with LiberaDataProductFilename"):
        filenaming.LiberaVersionPartitionedDataProductFilename.from_filename_parts(
            product_name=filename.split("_")[2], version="V1-2-3"
        )
    with pytest.raises(ValueError, match="Unable to create a valid filename"):
        filenaming.AbstractValidFilename.from_file_path(filename)


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (
            dict(
                product_name=DataProductIdentifier.aux_adm_cam,
                version="1.2.3",
                revision=dt.datetime(2028, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
            ),
            "LIBERA_AUX_ADM-CAM_V1-2-3_R20280102T112233000000.nc",
        ),
        (
            dict(
                product_name="ADM-IMAGER",
                version="V3-14-159",
                revision=dt.datetime(2027, 1, 2, 11, 22, 33),
                basepath="s3://bucket/prefix",
            ),
            "s3://bucket/prefix/LIBERA_AUX_ADM-IMAGER_V3-14-159_R20270102T112233000000.nc",
        ),
    ],
)
def test_LiberaVersionPartitionedDataProductFilename_from_filename_parts(parts, expected):
    """Creating a version-partitioned filename from parts round-trips through parsing"""
    fn = filenaming.LiberaVersionPartitionedDataProductFilename.from_filename_parts(**parts)
    assert str(fn.path) == expected
    assert filenaming.LiberaVersionPartitionedDataProductFilename(fn.path) == fn


def test_LiberaVersionPartitionedDataProductFilename_revision_defaults_to_call_time():
    """The default revision is the time of each call, not a single time fixed at import"""
    first, second = (
        dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC),
        dt.datetime(2027, 1, 2, 11, 22, 34, tzinfo=dt.UTC),
    )
    with mock.patch.object(filenaming, "datetime", wraps=dt.datetime) as mock_datetime:
        mock_datetime.now.side_effect = [first, second]
        fn1 = filenaming.LiberaVersionPartitionedDataProductFilename.from_filename_parts(
            product_name="ADM-CAM", version="V1-2-3"
        )
        fn2 = filenaming.LiberaVersionPartitionedDataProductFilename.from_filename_parts(
            product_name="ADM-CAM", version="V1-2-3"
        )
    assert fn1.filename_parts.revision == first
    assert fn2.filename_parts.revision == second


def test_LiberaVersionPartitionedDataProductFilename_archive_prefix():
    """A version-partitioned file has one archive location, its product name and version"""
    fn = filenaming.LiberaVersionPartitionedDataProductFilename(
        "s3://dropbox/LIBERA_AUX_ADM-CAM_V3-14-159_R20270102T112233000000.nc"
    )
    assert fn.archive_prefix == "ADM-CAM/V3-14-159"


@pytest.mark.parametrize(
    ("filename", "match"),
    [
        # Second-resolution revision
        ("LIBERA_AUX_ADM-CAM_V3-14-159_R27002112233.nc", "failed validation against regex pattern"),
        # Microsecond revision without the T separator
        ("LIBERA_AUX_ADM-CAM_V3-14-159_R20270103080910123456.nc", "failed validation against regex pattern"),
        # Revision without the R prefix
        ("LIBERA_AUX_ADM-CAM_V3-14-159_20270103T080910123456.nc", "failed validation against regex pattern"),
        # Revision in month 13
        ("LIBERA_AUX_ADM-CAM_V3-14-159_R20271303T080910123456.nc", "is not a real UTC time"),
        # No data level
        ("LIBERA_ADM-CAM_V3-14-159_R20270103T080910123456.nc", "failed validation against regex pattern"),
        # Data level that is not the product's
        ("LIBERA_L1B_ADM-CAM_V3-14-159_R20270103T080910123456.nc", "has data level L1B, but the data level of ADM-CAM"),
    ],
)
def test_LiberaVersionPartitionedDataProductFilename_invalid(filename, match):
    """Test that malformed version-partitioned data product filenames are rejected"""
    with pytest.raises(ValueError, match=match):
        filenaming.LiberaVersionPartitionedDataProductFilename(filename)


def test_LiberaVersionPartitionedDataProductFilename_impossible_date_leaves_path_unchanged():
    """Test that assigning a name with an impossible revision raises and keeps the original path"""
    original = "LIBERA_AUX_ADM-CAM_V3-14-159_R20270103T080910123456.nc"
    fn = filenaming.LiberaVersionPartitionedDataProductFilename(original)
    with pytest.raises(ValueError, match="is not a real UTC time"):
        fn.path = "LIBERA_AUX_ADM-CAM_V3-14-159_R20271303T080910123456.nc"
    assert fn.path.name == original


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("LIBERA_AUX_ADM-CAM_V3-14-159_R20270103T080910123456.nc", ProcessingStepIdentifier.aux_adm_cam),
        ("LIBERA_AUX_ADM-IMAGER_V3-14-159_R20270103T080910123456.nc", ProcessingStepIdentifier.aux_adm_imager),
    ],
)
def test_LiberaVersionPartitionedDataProductFilename_processing_step_id(filename, expected):
    """A version-partitioned file names the processing step that produces its product"""
    assert filenaming.LiberaVersionPartitionedDataProductFilename(filename).processing_step_id == expected


def test_partition_scheme_filename_classes_cover_every_written_scheme():
    """Every scheme the SDC writes maps to the filename class that names its products; L0 and CERES are not written"""
    assert set(filenaming.PARTITION_SCHEME_FILENAME_CLASSES) == {
        PartitionScheme.DAILY,
        PartitionScheme.EVENT,
        PartitionScheme.VERSION,
    }
    assert filenaming.PARTITION_SCHEME_FILENAME_CLASSES[PartitionScheme.DAILY] is filenaming.LiberaDataProductFilename
    assert filenaming.PARTITION_SCHEME_FILENAME_CLASSES[PartitionScheme.EVENT] is filenaming.LiberaDataProductFilename
    assert (
        filenaming.PARTITION_SCHEME_FILENAME_CLASSES[PartitionScheme.VERSION]
        is filenaming.LiberaVersionPartitionedDataProductFilename
    )


# Each external ancillary sample in tests/test_data/footprint_matching, with what its upstream name (the sample
# name without "_subset") parses to: class, product, version, applicable date and archive prefix.
ANCILLARY_SAMPLES = [
    pytest.param(
        "CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.2020041015_subset.nc",
        filenaming.CeresFilename,
        DataProductIdentifier.anc_ceres_noaa20_cldpix,
        "1P9test",
        "2020-04-10-15:00",
        "CERES-NOAA20-CLDPIX/2020/04/10",
        id="cldpix",
    ),
    pytest.param(
        "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.2026061100_subset.nc",
        filenaming.CeresFilename,
        DataProductIdentifier.anc_ceres_noaa20_ssf,
        "Edition1C",
        "2026-06-11-00:00",
        "CERES-NOAA20-SSF/2026/06/11",
        id="ssf",
    ),
    pytest.param(
        "AERDB_D3_VIIRS_NOAA20.A2026162.021.2026166001045_subset.nc",
        filenaming.ModisViirsDailyFilename,
        DataProductIdentifier.anc_viirs_noaa20_aod,
        "021",
        "2026-06-11",
        "VIIRS-NOAA20-AOD/2026/06/11",
        id="aod",
    ),
    pytest.param(
        "NISE_AMSR2_20260611_subset.HDFEOS",
        filenaming.NsidcNiseFilename,
        DataProductIdentifier.anc_nsidc_ice_snow,
        None,
        "2026-06-11",
        "NSIDC-ICE-SNOW/2026/06/11",
        id="nise",
    ),
]

# Upstream names of ancillary products with no sample in tests/test_data/footprint_matching, with what each parses to,
# as in ANCILLARY_SAMPLES.
ANCILLARY_UPSTREAM_NAMES = [
    pytest.param(
        "CLDPROP_D3_VIIRS_NOAA20.A2026147.011.2026151000710.nc",
        filenaming.ModisViirsDailyFilename,
        DataProductIdentifier.anc_viirs_noaa20_cloud_properties,
        "011",
        "2026-05-27",
        "VIIRS-NOAA20-CLOUD-PROPERTIES/2026/05/27",
        id="cloud-properties",
    ),
    pytest.param(
        "VJ143C1.A2026153.002.2026161161054.h5",
        filenaming.ModisViirsDailyFilename,
        DataProductIdentifier.anc_viirs_noaa20_brdf,
        "002",
        "2026-06-02",
        "VIIRS-NOAA20-BRDF/2026/06/02",
        id="brdf",
    ),
]

# Every concrete filename class, to check that each ancillary name is accepted by exactly one of them.
ALL_FILENAME_CLASSES = (
    filenaming.L0Filename,
    filenaming.LiberaGroundCcsdsFilename,
    filenaming.LiberaDataProductFilename,
    filenaming.ManifestFilename,
    filenaming.CeresFilename,
    filenaming.ModisViirsDailyFilename,
    filenaming.ModisIgbpZippedMemberFilename,
    filenaming.NsidcNiseFilename,
    filenaming.NsidcLandOceanMaskZippedMemberFilename,
    filenaming.Era5Filename,
    filenaming.ModisIgbpZippedFilename,
    filenaming.NsidcLandOceanMaskZippedFilename,
)


def _accepting_classes(name):
    """The filename classes whose constructor accepts the name."""
    accepted = []
    for filename_class in ALL_FILENAME_CLASSES:
        try:
            filename_class(name)
        except ValueError:
            continue
        accepted.append(filename_class)
    return accepted


@pytest.mark.parametrize(
    ("filename_class", "base"),
    [
        (filenaming.CeresFilename, filenaming.AbstractAncillaryHourlyDataProductFilename),
        (filenaming.ModisViirsDailyFilename, filenaming.AbstractAncillaryDailyDataProductFilename),
        (filenaming.NsidcNiseFilename, filenaming.AbstractAncillaryDailyDataProductFilename),
        (filenaming.Era5Filename, filenaming.AbstractAncillaryDailyDataProductFilename),
        (filenaming.ModisIgbpZippedFilename, filenaming.AbstractAncillaryYearlyDataProductFilename),
        (
            filenaming.NsidcLandOceanMaskZippedFilename,
            filenaming.AbstractAncillaryVersionPartitionedDataProductFilename,
        ),
        (filenaming.ModisIgbpZippedMemberFilename, filenaming.AbstractAncillaryZippedMemberFilename),
        (filenaming.NsidcLandOceanMaskZippedMemberFilename, filenaming.AbstractAncillaryZippedMemberFilename),
    ],
)
def test_ancillary_class_bases(filename_class, base):
    """Each ancillary class derives from the base of its partition scheme, and none is a Libera data product class.

    A file inside a zip is not an ancillary data product on its own, so its class is not an
    ``AbstractAncillaryDataProductFilename`` and has no partition key.
    """
    assert filename_class.__bases__ == (base,)
    assert not issubclass(filename_class, filenaming.AbstractDataProductFilename)
    is_member = base is filenaming.AbstractAncillaryZippedMemberFilename
    assert issubclass(filename_class, filenaming.AbstractAncillaryDataProductFilename) is not is_member
    assert hasattr(filename_class, "partition_key") is not is_member


@pytest.mark.parametrize(
    ("member_class", "name", "bad_name"),
    [
        pytest.param(
            filenaming.ModisIgbpZippedMemberFilename,
            "MCD12Q1.A2024001.h21v07.061.2025205222320.hdf",
            "MCD12Q1.A2024400.h21v07.061.2025205222320.hdf",
            id="igbp-tile",
        ),
        pytest.param(
            filenaming.NsidcLandOceanMaskZippedMemberFilename,
            "EASE2_M36km.LOCImask_land50_coast0km.964x406.bin",
            "EASE2_M36km.LOCImask_land50_coast0km.964x406.png",
            id="land-ocean-mask-grid",
        ),
    ],
)
def test_zipped_member_path_setter_keeps_previous_path_on_rejection(member_class, name, bad_name):
    """Setting a zip member's path to a name its class rejects raises and leaves the previous path in place.

    The member also cannot be built from parts, since its name is the provider's.
    """
    member = member_class(name)

    with pytest.raises(ValueError, match=f"is not a valid {member_class.__name__}|failed validation"):
        member.path = bad_name
    assert member.path.name == name
    with pytest.raises(NotImplementedError, match="cannot build one"):
        member_class.from_filename_parts()


@pytest.mark.parametrize(
    ("sample", "filename_class", "product", "version", "partition_key", "archive_prefix"), ANCILLARY_SAMPLES
)
def test_ancillary_sample_upstream_names_parse(
    fmatch_real_data_path, sample, filename_class, product, version, partition_key, archive_prefix
):
    """The name each provider gives a real file is recognised as exactly one product.

    External files are ingested under their providers' names, so everything the SDC records about one, and where it
    is stored, comes from parsing that name. A name that two classes accepted, or that parsed to the wrong product
    or date, would file the data in the wrong place.

    For each real sample file in the test data, the provider's name (the sample's name without ``_subset``) is
    parsed, and the test checks that only one class accepts it and that its product, version, partition key (the
    UTC day, or for CERES the UTC hour, the file's data is for) and archive prefix (the folder it is stored under in
    its bucket) are the expected ones.
    """
    sample_path = fmatch_real_data_path / sample
    assert sample_path.exists()
    _assert_upstream_name_parses(
        sample.replace("_subset", ""), filename_class, product, version, partition_key, archive_prefix
    )


@pytest.mark.parametrize(
    ("name", "filename_class", "product", "version", "partition_key", "archive_prefix"), ANCILLARY_UPSTREAM_NAMES
)
def test_ancillary_upstream_names_parse(name, filename_class, product, version, partition_key, archive_prefix):
    """Each upstream name with no sample resolves to its one class, product, version, partition key and archive
    prefix."""
    _assert_upstream_name_parses(name, filename_class, product, version, partition_key, archive_prefix)


def _assert_upstream_name_parses(name, filename_class, product, version, partition_key, archive_prefix):
    """Assert the upstream name parses to exactly the given class, product, version, partition key and archive
    prefix."""
    fn = filenaming.AbstractValidFilename.from_file_path(Path(name))

    assert type(fn) is filename_class
    assert _accepting_classes(name) == [filename_class]
    assert fn.data_product_id is product
    assert fn.filename_parts.version == version
    assert fn.partition_key == partition_key
    assert fn.archive_prefix == archive_prefix


@pytest.mark.parametrize(
    ("sample", "product"),
    [
        ("era5_single_levels_20260611T00_subset.nc", DataProductIdentifier.anc_era5_single_level),
        ("era5_pressure_levels_20260611T00_subset.nc", DataProductIdentifier.anc_era5_pressure_level),
    ],
)
def test_era5_name_built_from_sample_round_trips(fmatch_real_data_path, sample, product):
    """An ERA5 name built from a file's own times reads back as the same product, version and times.

    ERA5 downloads arrive with no usable name, so the SDC names them. The name that is built must be one the SDC
    then reads back unchanged, or a file would be stored under one day and looked up under another.

    The first and last hourly steps are read from a real ERA5 sample, and the end is set one hour after the last
    step, because a file's coverage ends at the first instant after its data. A name is built from those times, then
    parsed, and the product, version, start, revision, applicable date (the UTC day the file's data is for) and
    archive prefix (the folder it is stored under) must match what went in.
    """
    xr = pytest.importorskip("xarray")
    with xr.open_dataset(fmatch_real_data_path / sample) as ds:
        valid_times = ds["valid_time"].values
        assert str(ds["expver"].values) == "0001"  # expver 0001 is the final ERA5 stream
    utc_start = dt.datetime.fromisoformat(str(valid_times.min())[:19])
    # The end is exclusive: one hour after the last hourly step
    utc_end = dt.datetime.fromisoformat(str(valid_times.max())[:19]) + dt.timedelta(hours=1)
    revision = dt.datetime(2026, 8, 12, 16, 11, tzinfo=dt.UTC)

    fn = filenaming.Era5Filename.from_filename_parts(
        product_name=product, version="ERA5", utc_start=utc_start, utc_end=utc_end, revision=revision
    )

    assert fn.path.name == f"ECMWF_{product}_ERA5_20260611T000000_20260611T010000_R20260812T161100000000.nc"
    assert _accepting_classes(fn.path.name) == [filenaming.Era5Filename]
    parsed = filenaming.AbstractValidFilename.from_file_path(fn.path.name)
    assert parsed.data_product_id is product
    assert parsed.filename_parts.version == "ERA5"
    assert parsed.filename_parts.utc_start == utc_start.replace(tzinfo=dt.UTC)
    assert parsed.filename_parts.revision == revision
    assert parsed.applicable_date == dt.date(2026, 6, 11)
    assert parsed.archive_prefix == f"{product}/2026/06/11"


@pytest.mark.parametrize(
    ("name", "utc_start", "utc_end"),
    [
        pytest.param(
            "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_101103.2023010123.nc",
            dt.datetime(2023, 1, 1, 23, tzinfo=dt.UTC),
            dt.datetime(2023, 1, 2, tzinfo=dt.UTC),
            id="ceres-hour",
        ),
        pytest.param(
            "VJ143C1.A2026153.002.2026161161054.h5",
            dt.datetime(2026, 6, 2, tzinfo=dt.UTC),
            dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
            id="modis-viirs-day",
        ),
        pytest.param(
            "NISE_AMSR2_20260610.HDFEOS",
            dt.datetime(2026, 6, 10, tzinfo=dt.UTC),
            dt.datetime(2026, 6, 11, tzinfo=dt.UTC),
            id="nise-day",
        ),
        pytest.param(
            "MODIS-IGBP_061_2025_R20261020T120000000000.zip",
            dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
            dt.datetime(2027, 1, 1, tzinfo=dt.UTC),
            id="zipped-igbp-applicable-year",
        ),
        pytest.param("NSIDC-LAND-OCEAN-MASK_1_R20261020T120000000000.zip", None, None, id="zipped-mask"),
        pytest.param(
            "ECMWF_ERA5-SINGLE-LEVEL_ERA5T_20250101T000000_20250102T000000_R20251028T120000000000.nc",
            dt.datetime(2025, 1, 1, tzinfo=dt.UTC),
            dt.datetime(2025, 1, 2, tzinfo=dt.UTC),
            id="era5-steps",
        ),
    ],
)
def test_ancillary_names_give_their_coverage(name, utc_start, utc_end):
    """Each ancillary filename class reports the UTC period its file is used for.

    The SDC records this period with the file and uses it to decide which file a day of processing reads, so a
    wrong start or end would hand an algorithm the wrong hour's, day's or year's data, or none.

    One name per class is parsed and its ``utc_start`` and ``utc_end`` compared with the period that name should
    cover: an hour, a day, a granule's own span, a file's hourly steps, or for IGBP the year after the one its map
    describes, the year it is applied to.
    Every end is the first instant after the period. The land/ocean mask expects ``None`` for both, since it is
    used at every time.
    """
    fn = filenaming.AbstractValidFilename.from_file_path(name)

    assert fn.filename_parts.utc_start == utc_start
    assert fn.filename_parts.utc_end == utc_end


@pytest.mark.parametrize(
    ("name", "filename_class", "expected"),
    [
        pytest.param(
            "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_101103.2023010100.nc",
            filenaming.CeresFilename,
            {"configuration_code": "101103"},
            id="ceres-configuration-code",
        ),
        pytest.param(
            "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_101103.2023010100.nc",
            filenaming.CeresFilename,
            {"data_product_id": DataProductIdentifier.anc_ceres_noaa20_ssf, "version": "Edition1C"},
            id="ceres-ssf-edition",
        ),
        pytest.param(
            "ECMWF_ERA5-SINGLE-LEVEL_ERA5T_20250101T000000_20250102T000000_R20251028T120000000000.nc",
            filenaming.Era5Filename,
            {"version": "ERA5T", "applicable_date": dt.date(2025, 1, 1)},
            id="era5-day",
        ),
        pytest.param(
            "ECMWF_ERA5-PRESSURE-LEVEL_ERA5_20250101T120000_20250102T120000_R20251028T120000000000.nc",
            filenaming.Era5Filename,
            {"applicable_date": dt.date(2025, 1, 1)},
            id="era5-crossing-midnight",
        ),
        pytest.param(
            "MCD12Q1.A2024001.h21v07.061.2025205222320.hdf",
            filenaming.ModisIgbpZippedMemberFilename,
            {
                "tile": "h21v07",
                "acquisition_date": dt.date(2024, 1, 1),
                "production_time": dt.datetime(2025, 7, 24, 22, 23, 20, tzinfo=dt.UTC),
            },
            id="igbp-tile",
        ),
        pytest.param(
            "EASE2_M03km.LOCImask_land50_coast0km.11568x4872.bin",
            filenaming.NsidcLandOceanMaskZippedMemberFilename,
            {"resolution_km": 3.0, "columns": 11568, "rows": 4872},
            id="mask-3km",
        ),
    ],
)
def test_ancillary_names_beyond_the_samples(name, filename_class, expected):
    """Valid provider names that the sample files do not happen to show are still accepted.

    The samples cover one file of each product, but providers also use other values in the same form: another
    production strategy, another satellite orbit, a granule that ends after midnight. A class that only accepted
    the sample's exact shape would reject real files at ingest.

    Each case is a real name with a field the samples lack. Only its own class may accept it, and the parts named
    in the case must parse to the expected values.
    """
    assert _accepting_classes(name) == [filename_class]
    fn = filename_class(name)

    for part, value in expected.items():
        assert getattr(fn.filename_parts, part) == value


@pytest.mark.parametrize(
    ("name", "filename_class"),
    [
        pytest.param(
            "CER_SSF_Aqua-FM3-MODIS_Edition4A_403406.2020040115.nc", filenaming.CeresFilename, id="ceres-platform"
        ),
        pytest.param(
            "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_101103.2023010124.nc", filenaming.CeresFilename, id="ceres-hour-24"
        ),
        pytest.param(
            "FLASH_SSF_NOAA20-FM6-VIIRS_Version1B_405410.2026071200.nc",
            filenaming.CeresFilename,
            id="ceres-flashflux-collection",
        ),
        pytest.param(
            "AERDB_D3_VIIRS_SNPP.A2026270.021.2026274001051.nc",
            filenaming.ModisViirsDailyFilename,
            id="viirs-l3-platform",
        ),
        pytest.param(
            "AERDB_D3_VIIRS_NOAA20.A2025366.021.2026274001051.nc",
            filenaming.ModisViirsDailyFilename,
            id="viirs-l3-doy-366",
        ),
        pytest.param(
            "AERDB_D3_VIIRS_NOAA20.A2026270.021.2026274001051.h5",
            filenaming.ModisViirsDailyFilename,
            id="viirs-l3-extension",
        ),
        pytest.param(
            "AERDB_D3_VIIRS_NOAA20.A2026270.h21v07.021.2026274001051.nc",
            filenaming.ModisViirsDailyFilename,
            id="viirs-l3-tile-on-global-grid",
        ),
        pytest.param(
            "MCD12Q1.A2024001.061.2025205222320.hdf", filenaming.ModisIgbpZippedMemberFilename, id="igbp-no-tile"
        ),
        pytest.param(
            "MCD12Q1.A2024001.h21v07.061.2025205222320.nc",
            filenaming.ModisIgbpZippedMemberFilename,
            id="igbp-extension",
        ),
        pytest.param(
            "MCD12Q1.A2024001.h21v07.061.2025366222320.hdf",
            filenaming.ModisIgbpZippedMemberFilename,
            id="igbp-production-doy-366",
        ),
        pytest.param("NISE_SSMISF18_20260610.HDFEOS", filenaming.NsidcNiseFilename, id="nise-sensor"),
        pytest.param("NISE_AMSR2_20260231.HDFEOS", filenaming.NsidcNiseFilename, id="nise-date"),
        pytest.param(
            "EASE2_T6.25km.LOCImask_land50_coast0km.5552x2160.bin",
            filenaming.NsidcLandOceanMaskZippedMemberFilename,
            id="mask-temperate-grid",
        ),
        pytest.param(
            "EASE2_M36km.LOCImask_land50_coast0km.964x406.png",
            filenaming.NsidcLandOceanMaskZippedMemberFilename,
            id="mask-browse-image",
        ),
        pytest.param(
            "ECMWF_ERA5-SINGLE-LEVEL_ERA5X_20250101T000000_20250102T000000_R20251028T120000000000.nc",
            filenaming.Era5Filename,
            id="era5-stream",
        ),
        pytest.param(
            "ECMWF_CERES-NOAA20-SSF_ERA5_20250101T000000_20250102T000000_R20251028T120000000000.nc",
            filenaming.Era5Filename,
            id="era5-product",
        ),
        pytest.param(
            "ECMWF_ERA5-SINGLE-LEVEL_ERA5_20250102T000000_20250101T000000_R20251028T120000000000.nc",
            filenaming.Era5Filename,
            id="era5-end-before-start",
        ),
        pytest.param(
            # The end is exclusive, so a file's end must be after its start: a one-step file ends an hour later
            "ECMWF_ERA5-SINGLE-LEVEL_ERA5_20250101T000000_20250101T000000_R20251028T120000000000.nc",
            filenaming.Era5Filename,
            id="era5-end-at-start",
        ),
        pytest.param(
            "CERES-NOAA20-SSF_061_2025_R20261020T120000000000.zip",
            filenaming.ModisIgbpZippedFilename,
            id="zipped-daily-product",
        ),
        pytest.param(
            "MODIS-IGBP_061-2025_2024_R20261020T120000000000.zip",
            filenaming.ModisIgbpZippedFilename,
            id="zipped-igbp-collection-punctuation",
        ),
        pytest.param(
            "MODIS-IGBP_061_2024_R20261320T120000000000.zip",
            filenaming.ModisIgbpZippedFilename,
            id="zipped-igbp-revision-month-13",
        ),
        pytest.param(
            "MODIS-IGBP_061_2024_R20261020T120000000000.tar.gz",
            filenaming.ModisIgbpZippedFilename,
            id="zipped-igbp-extension",
        ),
        pytest.param(
            "MODIS-IGBP_061_R20261020T120000000000.zip",
            filenaming.ModisIgbpZippedFilename,
            id="zipped-igbp-no-data-year",
        ),
        pytest.param(
            "NSIDC-LAND-OCEAN-MASK_1_20000101_R20261020T120000000000.zip",
            filenaming.NsidcLandOceanMaskZippedFilename,
            id="zipped-mask-publication-date",
        ),
        pytest.param(
            "NSIDC-LAND-OCEAN-MASK_1_R20261320T120000000000.zip",
            filenaming.NsidcLandOceanMaskZippedFilename,
            id="zipped-mask-revision-month-13",
        ),
    ],
)
def test_ancillary_malformed_names_rejected(name, filename_class):
    """A name with one broken field is rejected, by its own class and by the lookup that tries every class.

    A file is archived and recorded from its name alone, so a name that parsed with a wrong field would be stored
    under the wrong product, date or version. Rejecting it where it is first read lets the person who named the
    file fix it.

    Each case is a valid name with one fault: a field out of range, a missing or extra field, another product's
    name, or a wrong extension. The case is given first to the class that owns the form, which must raise, and
    then to ``AbstractValidFilename.from_file_path``, which must find no other class that accepts it.
    """
    with pytest.raises(ValueError, match="failed validation|is not a valid"):
        filename_class(name)

    with pytest.raises(ValueError, match="Unable to create a valid filename"):
        filenaming.AbstractValidFilename.from_file_path(name)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("MODIS-IGBP_2025_2024_R20261020T120000000000.zip", id="collection-not-three-digits"),
        pytest.param("MODIS-IGBP_061_20250724_R20261020T120000000000.zip", id="date-where-the-data-year-goes"),
        pytest.param("MODIS-IGBP_061_24_R20261020T120000000000.zip", id="two-digit-data-year"),
    ],
)
def test_igbp_zip_named_out_of_form_is_told_its_form(name):
    """An IGBP zip whose name is not in its form is refused with the form to use.

    An IGBP zip is named by its three-digit collection and the four-digit year its map describes. A person building
    a zip by hand, or handing one to ``s3-utils put``, needs to be told the right form, not shown a pattern that
    failed to match.

    Each case breaks the form in one field: a collection that is not three digits, or a full date or a two-digit
    year where the data year goes. Both ``ModisIgbpZippedFilename`` and ``AbstractValidFilename.from_file_path``,
    the lookup that tries every class, must raise ``ValueError`` whose message contains the zip's name form, and
    the class's message must not also tell the reader to correct a field, since the form is the fix.
    """
    form = ZIPPED_FORMS[DataProductIdentifier.anc_modis_igbp]
    with pytest.raises(ValueError, match="Name it") as excinfo:
        filenaming.ModisIgbpZippedFilename(name)
    assert form in str(excinfo.value)
    assert "Correct the field in the name" not in str(excinfo.value)

    with pytest.raises(ValueError, match="Name it") as excinfo:
        filenaming.AbstractValidFilename.from_file_path(name)
    assert form in str(excinfo.value)


@pytest.mark.parametrize(
    ("name", "filename_class", "product", "version", "partition_key", "utc_start", "utc_end", "archive_prefix"),
    [
        pytest.param(
            "MODIS-IGBP_061_2025_R20261020T120000000000.zip",
            filenaming.ModisIgbpZippedFilename,
            DataProductIdentifier.anc_modis_igbp,
            "061",
            "2026",
            dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
            dt.datetime(2027, 1, 1, tzinfo=dt.UTC),
            "MODIS-IGBP/061/2025",
            id="igbp",
        ),
        pytest.param(
            "NSIDC-LAND-OCEAN-MASK_1_R20261020T120000000000.zip",
            filenaming.NsidcLandOceanMaskZippedFilename,
            DataProductIdentifier.anc_nsidc_land_ocean_mask,
            "1",
            "1",
            None,
            None,
            "NSIDC-LAND-OCEAN-MASK/1",
            id="land-ocean-mask",
        ),
    ],
)
def test_zipped_name_parses(name, filename_class, product, version, partition_key, utc_start, utc_end, archive_prefix):
    """A zip's name gives everything the SDC records about the zip.

    IGBP and the land/ocean mask each arrive as one zip, and the zip's name is the only source for where it is
    stored, which version it is, and which observations it is used for. A field read wrongly here would apply a
    year's land cover to the wrong year or store it in the wrong folder.

    One IGBP name and one mask name are parsed and every part compared with what the name says. For IGBP the
    version is the collection, the partition key and coverage are the year after the one its map describes, and it
    is stored under its collection. For the mask the version and partition key are the version in its name, it is
    stored under that version, and it has no coverage because it is used at every time. The full path the zip is
    stored at in a bucket is checked too, and that the zip is not treated as a daily file.
    """
    fn = filenaming.AbstractValidFilename.from_file_path(name)

    assert type(fn) is filename_class
    assert _accepting_classes(name) == [filename_class]
    assert fn.data_product_id is product
    assert fn.version == version
    assert fn.partition_key == partition_key
    assert fn.revision == dt.datetime(2026, 10, 20, 12, tzinfo=dt.UTC)
    assert fn.filename_parts.utc_start == utc_start
    assert fn.filename_parts.utc_end == utc_end
    assert fn.archive_prefix == archive_prefix
    assert fn.generate_prefixed_path("s3://bucket") == S3Path(f"s3://bucket/{archive_prefix}/{name}")
    assert not isinstance(fn, filenaming.AbstractAncillaryDailyDataProductFilename)


def test_igbp_zip_applies_to_the_year_after_its_data():
    """An IGBP zip names the year its map describes and is applied to the year after.

    Observations in a year use the map of the year before, so a zip's partition, which decides the days it serves,
    is a year later than the data year in its name. Getting this backwards would apply each map to its own year,
    which the science team does not allow.

    A zip of data year 2025 is parsed; its data year must be 2025 and its applicable year and partition key 2026.
    """
    fn = filenaming.ModisIgbpZippedFilename("MODIS-IGBP_061_2025_R20261020T120000000000.zip")

    assert fn.filename_parts.data_year == 2025
    assert fn.filename_parts.applicable_year == 2026
    assert fn.partition_key == "2026"


def test_zipped_member_classes_cover_the_ancillary_products_with_no_file_per_day():
    """Every ancillary product that is neither daily nor hourly is zipped and has a class for the files it holds.

    IGBP and the land/ocean mask have no file per day or hour, so the SDC zips their files. A product of that kind
    with no member class could be neither unpacked nor told apart from a loose file.

    The products listed in ``ANCILLARY_ZIPPED_MEMBER_CLASSES`` must be exactly the ancillary products whose
    partition scheme is YEARLY or VERSION.
    """
    no_file_per_day = {
        product
        for product in DataProductIdentifier
        if product.data_level is DataLevel.ANC
        and product.partition_scheme in (PartitionScheme.YEARLY, PartitionScheme.VERSION)
    }

    assert set(filenaming.ANCILLARY_ZIPPED_MEMBER_CLASSES) == no_file_per_day


# Each zipped member sample in tests/test_data/footprint_matching, with the zip there that holds it, its member
# class, product and version.
ARCHIVE_MEMBER_SAMPLES = [
    pytest.param(
        FMATCH_REAL_ZIP_MEMBER_SAMPLES[DataProductIdentifier.anc_modis_igbp],
        FMATCH_REAL_ZIP_NAMES[DataProductIdentifier.anc_modis_igbp],
        filenaming.ModisIgbpZippedMemberFilename,
        DataProductIdentifier.anc_modis_igbp,
        "061",
        id="igbp",
    ),
    pytest.param(
        FMATCH_REAL_ZIP_MEMBER_SAMPLES[DataProductIdentifier.anc_nsidc_land_ocean_mask],
        FMATCH_REAL_ZIP_NAMES[DataProductIdentifier.anc_nsidc_land_ocean_mask],
        filenaming.NsidcLandOceanMaskZippedMemberFilename,
        DataProductIdentifier.anc_nsidc_land_ocean_mask,
        "1",
        id="land-ocean-mask",
    ),
]


@pytest.mark.parametrize(("sample", "archive_name", "member_class", "product", "version"), ARCHIVE_MEMBER_SAMPLES)
def test_zipped_member_sample_names_parse_only_inside_their_zip(
    fmatch_real_data_path, sample, archive_name, member_class, product, version
):
    """A file that belongs inside a zip is recognised there, and refused on its own.

    An IGBP tile or a mask grid is one of many files the SDC stores as one zip. A reader needs to pick these files
    out of the zip by name, but a loose one must not be ingested alone, or the archive would hold part of a map
    with no way to tell.

    For a real tile and a real grid from the test data, the provider's name is parsed through its zip's
    ``member_filename``, from inside a directory of the zip. It must come back as the product's member class with
    the right product and version and no coverage. Asking for its archive prefix must raise ``TypeError``, it
    must have no partition key, and parsing the loose name with ``from_file_path`` must raise ``ValueError`` naming the zip's
    form.
    """
    sample_path = fmatch_real_data_path / sample
    assert sample_path.exists()
    upstream_name = sample.replace("_subset", "")
    archive = filenaming.AbstractValidFilename.from_file_path(archive_name)

    member = archive.member_filename(f"some/directory/{upstream_name}")

    assert type(member) is member_class
    assert _accepting_classes(upstream_name) == [member_class]
    assert member.data_product_id is product
    assert member.filename_parts.version == version
    assert member.filename_parts.utc_start is None
    assert member.filename_parts.utc_end is None
    with pytest.raises(TypeError, match="archived as a whole"):
        _ = member.archive_prefix
    assert not hasattr(member, "partition_key")
    with pytest.raises(ValueError, match="ingested only inside a zip named") as excinfo:
        filenaming.AbstractValidFilename.from_file_path(upstream_name)
    assert ZIPPED_FORMS[product] in str(excinfo.value)


@pytest.mark.parametrize(("sample", "archive_name", "member_class", "product", "version"), ARCHIVE_MEMBER_SAMPLES)
def test_zip_sample_parses_and_holds_its_member_sample(
    fmatch_real_data_path, sample, archive_name, member_class, product, version
):
    """A zip from the test data parses as its product's zip, and holds the real member sample under its upstream name.

    The SDC ingests IGBP and the land/ocean mask only as zips it builds, so the zip itself, not only its name, must
    be what the filename classes accept: a zip whose path parses but whose files do not would pass ingest and fail
    the first run that unpacks it.

    The zip's path must parse with ``from_file_path`` as the product's zip, of the sample's version. Every file in
    it must parse through ``member_filename`` as the product's member class, and the zip must hold exactly the
    loose sample, under the sample's name without ``_subset``, byte for byte, so the zip and the loose file cannot
    drift apart.
    """
    archive_path = fmatch_real_data_path / archive_name
    archive = filenaming.AbstractValidFilename.from_file_path(archive_path)

    assert archive.data_product_id is product
    assert archive.filename_parts.version == version
    with zipfile.ZipFile(archive_path) as zip_file:
        members = {name: zip_file.read(name) for name in zip_file.namelist()}
    assert members == {sample.replace("_subset", ""): (fmatch_real_data_path / sample).read_bytes()}
    for name in members:
        assert type(archive.member_filename(name)) is member_class


@pytest.mark.parametrize(
    ("archive_name", "member_name"),
    [
        pytest.param("MODIS-IGBP_061_2024_R20261020T120000000000.zip", "00README.txt", id="readme"),
        pytest.param(
            "MODIS-IGBP_061_2024_R20261020T120000000000.zip",
            "EASE2_M36km.LOCImask_land50_coast0km.964x406.bin",
            id="other-products-file",
        ),
        pytest.param(
            "NSIDC-LAND-OCEAN-MASK_1_R20261020T120000000000.zip",
            "global/EASE2_M36km.LOCImask_land50_coast0km.964x406.png",
            id="browse-image",
        ),
        pytest.param(
            "NSIDC-LAND-OCEAN-MASK_1_R20261020T120000000000.zip",
            "temperate/EASE2_T6.25km.LOCImask_land50_coast0km.5552x2160.bin",
            id="temperate-grid",
        ),
        pytest.param("NSIDC-LAND-OCEAN-MASK_1_R20261020T120000000000.zip", "global/", id="directory"),
    ],
)
def test_zipped_member_filename_is_none_for_other_files(archive_name, member_name):
    """Files in a zip that are not the product's data are passed over, not treated as errors.

    Providers ship a README, browse images and other grids alongside the data, and those end up in the zip. A
    reader looping over the zip must be able to skip them, so the answer for such a file is ``None``.

    Each case asks an IGBP or mask zip about one name that is not its product's data: a README, another
    product's file, an image, a grid of a region the SDC does not use, and a directory entry. Each must give
    ``None``.
    """
    archive = filenaming.AbstractValidFilename.from_file_path(archive_name)

    assert archive.member_filename(member_name) is None


@pytest.mark.parametrize(
    ("member_name", "message"),
    [
        pytest.param(
            "MCD12Q1.A2024400.h21v07.061.2025205222320.hdf",
            "is not a valid ModisIgbpZippedMemberFilename",
            id="doy-400",
        ),
        pytest.param(
            "AERDB_D3_VIIRS_NOAA20.A2026270.021.2026274001051.nc",
            "Construct it with ModisViirsDailyFilename",
            id="daily-product-in-igbp-archive",
        ),
    ],
)
def test_zipped_member_filename_raises_for_a_damaged_member(member_name, message):
    """A file that looks like the product's data but has a bad field is an error, not something to skip.

    Skipping it would quietly leave a tile out of the map. A damaged or misplaced data file means the zip was built
    wrongly, and the person who built it needs to hear that.

    An IGBP zip is asked about a tile whose day of year does not exist, and about a daily product's file placed
    in it. Each must raise ``ValueError`` with a message that says what is wrong with that name.
    """
    archive = filenaming.ModisIgbpZippedFilename("MODIS-IGBP_061_2025_R20261020T120000000000.zip")

    with pytest.raises(ValueError, match=message):
        archive.member_filename(member_name)


@pytest.mark.parametrize(
    ("filename_class", "name", "message"),
    [
        pytest.param(
            filenaming.ModisViirsDailyFilename,
            "MCD12Q1.A2024001.h21v07.061.2025205222320.hdf",
            "Parse a tile with ModisIgbpZippedMemberFilename, and ingest a year's tiles in one zip named",
            id="igbp-tile-as-daily",
        ),
        pytest.param(
            filenaming.ModisIgbpZippedMemberFilename,
            "AERDB_D3_VIIRS_NOAA20.A2026270.021.2026274001051.nc",
            "Construct it with ModisViirsDailyFilename",
            id="daily-product-as-igbp-tile",
        ),
    ],
)
def test_ancillary_wrong_form_error_gives_its_own_next_action(filename_class, name, message):
    """A name rejected for its form says what to use instead, without the advice to correct a field."""
    with pytest.raises(ValueError, match=message) as excinfo:
        filename_class(name)
    assert "Correct the field in the name" not in str(excinfo.value)


def test_ancillary_impossible_date_reassignment_leaves_path_unchanged():
    """Assigning a name with an impossible date raises and keeps the original path"""
    original = "NISE_AMSR2_20260610.HDFEOS"
    fn = filenaming.NsidcNiseFilename(original)
    with pytest.raises(ValueError, match="is not a valid NsidcNiseFilename.*Correct the field in the name"):
        fn.path = "NISE_AMSR2_20260231.HDFEOS"
    assert fn.path.name == original
    assert fn.applicable_date == dt.date(2026, 6, 10)


def test_ancillary_parse_only_class_cannot_build_a_name():
    """Classes for provider-named files parse names and refuse to build one."""
    with pytest.raises(NotImplementedError, match="cannot build one"):
        filenaming.CeresFilename.from_filename_parts()

    with pytest.raises(NotImplementedError, match="cannot build one"):
        filenaming.CeresFilename._format_filename_parts()


def test_era5_name_revision_defaults_to_now():
    """An ERA5 name built without a revision is stamped with the current UTC time.

    The revision tells two downloads of the same day apart, and the newer one is the one used. Defaulting it to the
    time the file is named means a second download is always the newer revision without the caller working it out.

    The clock is read before and after building a name with no revision given, and the revision in the name must
    fall between the two readings.
    """
    before = dt.datetime.now(tz=dt.UTC)
    fn = filenaming.Era5Filename.from_filename_parts(
        product_name=DataProductIdentifier.anc_era5_single_level,
        version="ERA5T",
        utc_start=dt.datetime(2025, 1, 1),
        utc_end=dt.datetime(2025, 1, 2),
    )
    after = dt.datetime.now(tz=dt.UTC)

    # The revision keeps microseconds, so it lands between the two clock reads.
    assert before <= fn.filename_parts.revision <= after


@pytest.mark.parametrize(
    ("product_id", "start", "expected_key"),
    [
        (DataProductIdentifier.l1a_icie_nom_hk_swc_365nm_trimmed, "20270102T013000", "20270102T013000"),
        (DataProductIdentifier.l1a_icie_nom_hk_swc_365nm_trimmed, "20270102T193000", "20270102T193000"),
        (DataProductIdentifier.cal_swc_365nm, "20270102T013000", "20270102T013000"),
        (DataProductIdentifier.cal_swc_365nm, "20270102T193000", "20270102T193000"),
    ],
)
def test_LiberaDataProductFilename_event_partition_key_is_its_start(product_id, start, expected_key):
    """Two events of one ObsID on one day have different keys, their starts, and the same applicable date"""
    name = f"LIBERA_{product_id.data_level}_{product_id}_V1-0-0_{start}_20270102T220000_R20270103T080910123456.nc"
    filename = filenaming.LiberaDataProductFilename(name)
    assert filename.partition_key == expected_key
    assert filename.applicable_date == dt.date(2027, 1, 2)


def test_LiberaDataProductFilename_partition_key_version_and_revision():
    """A daily file's key is its applicable date, its version PEP 440, and its revision a UTC datetime"""
    filename = filenaming.LiberaDataProductFilename(
        "LIBERA_L1B_RAD-4CH_V3-14-159RC1_20270102T000000_20270103T000000_R20270103T080910123456.nc"
    )
    assert filename.partition_key == "2027-01-02"
    assert filename.version == "3.14.159rc1"
    assert filename.filename_parts.version == "V3-14-159RC1"
    assert filename.revision == dt.datetime(2027, 1, 3, 8, 9, 10, 123456, tzinfo=dt.UTC)


def test_LiberaVersionPartitionedDataProductFilename_partition_key_is_its_pep440_version():
    """A version-partitioned file's key is its PEP 440 version; its archive prefix keeps the filename form"""
    filename = filenaming.LiberaVersionPartitionedDataProductFilename(
        "LIBERA_AUX_ADM-CAM_V1-2-3RC1_R20270102T112233000000.nc"
    )
    assert filename.partition_key == "1.2.3rc1"
    assert filename.version == "1.2.3rc1"
    assert filename.archive_prefix == "ADM-CAM/V1-2-3RC1"
    assert filename.revision == dt.datetime(2027, 1, 2, 11, 22, 33, tzinfo=dt.UTC)


@pytest.mark.parametrize("version", ["V1-2-3", "V1-2-3RC1", "V10-0-12", "V0-0-0RC9"])
def test_libera_version_to_pep440_inverts_format_from_semantic_version(version):
    """A filename version converted to PEP 440 and back is unchanged"""
    assert filenaming.format_from_semantic_version(filenaming._libera_version_to_pep440(version)) == version


@pytest.mark.parametrize("version", ["V--", "V1--3", "V-2-3RC1"])
def test_version_with_an_empty_part_is_rejected(version):
    """A version part with no digits is not a version, in a filename or on its own"""
    assert not filenaming.check_version_number_format(version)
    with pytest.raises(ValueError, match="failed validation against regex pattern"):
        filenaming.LiberaDataProductFilename(
            f"LIBERA_L1B_RAD-4CH_{version}_20270102T000000_20270103T000000_R20270103T080910123456.nc"
        )


def test_LiberaGroundCcsdsFilename_partition_key_is_its_bin_start():
    """A ground-test capture's key is its two-hour bin start; its name carries no version or revision"""
    filename = filenaming.LiberaGroundCcsdsFilename("LIBERA_SDC_1057_ccsds_2025_318_12_00_00")
    assert filename.partition_key == "2025-11-14-12:00"
    assert filename.version is None
    assert filename.revision is None


@pytest.mark.parametrize(
    "name",
    [
        "LIBERA_SDC_1057_ccsds_2025_318_13_00_00",  # odd hour
        "LIBERA_SDC_1057_ccsds_2025_318_12_20_00",  # minutes
        "LIBERA_SDC_1057_ccsds_2025_318_12_00_01",  # seconds
    ],
)
def test_LiberaGroundCcsdsFilename_rejects_a_time_that_is_not_a_bin_start(name):
    """A ground-test capture named by a time that does not start a two-hour bin is rejected where it is named"""
    with pytest.raises(ValueError, match="is not the start of a two-hour bin"):
        filenaming.LiberaGroundCcsdsFilename(name)
    with pytest.raises(ValueError, match="is not the start of a two-hour bin"):
        filenaming.LiberaGroundCcsdsFilename.from_filename_parts(
            apid=1057, year=2025, doy=318, hour=int(name[-8:-6]), minute=int(name[-5:-3]), second=int(name[-2:])
        )


@pytest.mark.parametrize(
    "name",
    ["P1590011SOMESCIENCEAAA99030231459001.PDS", "P1590011SOMESCIENCEAAA99030231459000.PDS"],
)
def test_L0Filename_has_no_partition_key_or_version(name):
    """An EDOS name carries no chunk start or version; its revision is its UTC creation time"""
    filename = filenaming.L0Filename(name)
    assert filename.partition_key is None
    assert filename.version is None
    assert filename.revision == dt.datetime(1999, 1, 30, 23, 14, 59, tzinfo=dt.UTC)


@pytest.mark.parametrize(
    ("filename_class", "name", "partition_key", "revision"),
    [
        (filenaming.CeresFilename, "CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.2020041015.nc", "2020-04-10-15:00", None),
        (filenaming.CeresFilename, "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_101103.2023010100.nc", "2023-01-01-00:00", None),
        (
            filenaming.ModisViirsDailyFilename,
            "AERDB_D3_VIIRS_NOAA20.A2026270.021.2026274001051.nc",
            "2026-09-27",
            dt.datetime(2026, 10, 1, 0, 10, 51, tzinfo=dt.UTC),
        ),
        (filenaming.NsidcNiseFilename, "NISE_AMSR2_20260610.HDFEOS", "2026-06-10", None),
        (
            filenaming.ModisIgbpZippedFilename,
            "MODIS-IGBP_061_2025_R20261020T120000000000.zip",
            "2026",
            dt.datetime(2026, 10, 20, 12, tzinfo=dt.UTC),
        ),
        (
            filenaming.NsidcLandOceanMaskZippedFilename,
            "NSIDC-LAND-OCEAN-MASK_1_R20261020T120000000000.zip",
            "1",
            dt.datetime(2026, 10, 20, 12, tzinfo=dt.UTC),
        ),
        (
            filenaming.Era5Filename,
            "ECMWF_ERA5-SINGLE-LEVEL_ERA5T_20250101T000000_20250102T000000_R20251028T120000000000.nc",
            "2025-01-01",
            dt.datetime(2025, 10, 28, 12, tzinfo=dt.UTC),
        ),
    ],
)
def test_ancillary_partition_key_version_and_revision(filename_class, name, partition_key, revision):
    """Each ancillary file reports the partition key, version and revision the SDC records for it.

    These three values are how a file is found again: the key says which hour, day or version it belongs to, the
    version which release of the provider's product it is, and the revision which of two copies is newer. They must
    be in one agreed form for every product, whatever the provider's name looks like.

    One name per class is parsed. Its partition key must be in the form of its product's scheme (an hour, a date,
    a year, or a version; for an IGBP zip, the year it is applied to), its ``version`` must be the one parsed
    from the name, and its ``revision`` must be the time the name carries, or ``None`` where the name carries none.
    """
    filename = filename_class(name)
    assert filename.partition_key == partition_key
    assert filename.version == filename.filename_parts.version
    assert filename.revision == revision


@pytest.mark.parametrize(
    "product_id",
    [
        dpi
        for dpi in DataProductIdentifier
        if dpi.partition_scheme in (PartitionScheme.TWO_HOUR, PartitionScheme.HOURLY)
    ],
)
def test_LiberaDataProductFilename_rejects_two_hour_and_hourly_products(product_id):
    """An L0 or CERES product named in the Libera data product form is rejected where it is named"""
    name = (
        f"LIBERA_{product_id.data_level}_{product_id}_V1-2-3_20270102T000000_20270102T020000_R20270102T112233000000.nc"
    )
    with pytest.raises(ValueError, match="this form names only DAILY and EVENT products"):
        filenaming.LiberaDataProductFilename(name)
    with pytest.raises(ValueError, match="this form names only DAILY and EVENT products"):
        filenaming.AbstractValidFilename.from_file_path(name)


@pytest.mark.parametrize(
    "product_id",
    [DataProductIdentifier.anc_modis_igbp, DataProductIdentifier.anc_nsidc_land_ocean_mask],
)
def test_LiberaVersionPartitionedDataProductFilename_rejects_zipped_products(product_id):
    """IGBP and the land/ocean mask are ingested only as zips, so the Libera version-partitioned form is rejected"""
    with pytest.raises(ValueError, match="is ingested only as a zip"):
        filenaming.LiberaVersionPartitionedDataProductFilename(
            f"LIBERA_ANC_{product_id}_V1-0-0_R20270102T112233000000.nc"
        )
