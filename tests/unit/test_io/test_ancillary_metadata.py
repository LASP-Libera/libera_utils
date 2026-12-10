"""Tests for reading an external ancillary file's version and revision from its own metadata"""

import datetime as dt
import shutil

import h5py
import netCDF4
import numpy as np
import pytest
from pyhdf import SD

from libera_utils.io.ancillary_metadata import AncillaryFileMetadata, read_ancillary_file_metadata
from libera_utils.io.filenaming import AbstractValidFilename

SSF_NAME = "CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.2026061100.nc"
CLDPIX_NAME = "CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.2020041015.nc"
NISE_NAME = "NISE_AMSR2_20260611.HDFEOS"
SDR_RADIANCE_NAME = "IVCDB_j01_d20241002_t1244587_e1246229_b67009_c20241004192414197049_oebc_ops.h5"
SDR_GEOLOCATION_NAME = "ICDBG_j01_d20241002_t1244587_e1246229_b67009_c20241004192414197049_oebc_ops.h5"
SDR_CREATION_TIME = dt.datetime(2024, 10, 4, 19, 24, 14, 197049, tzinfo=dt.UTC)

NISE_CORE_METADATA = """GROUP                  = INVENTORYMETADATA
  GROUP                  = ECSDATAGRANULE
    OBJECT                 = PRODUCTIONDATETIME
      NUM_VAL              = 1
      VALUE                = "2026-06-10T12:28:08.00Z"
    END_OBJECT             = PRODUCTIONDATETIME

    OBJECT                 = LOCALVERSIONID
      NUM_VAL              = 1
      VALUE                = "7"
    END_OBJECT             = LOCALVERSIONID
  END_GROUP              = ECSDATAGRANULE

  GROUP                  = COLLECTIONDESCRIPTIONCLASS
    OBJECT                 = VERSIONID
      NUM_VAL              = 1
      VALUE                = 1
    END_OBJECT             = VERSIONID
  END_GROUP              = COLLECTIONDESCRIPTIONCLASS
END_GROUP              = INVENTORYMETADATA
END
"""


def _upstream_copy(fmatch_real_data_path, tmp_path, name):
    """Copy a shortened sample granule into tmp_path under its upstream name, which the filename classes parse."""
    sample = fmatch_real_data_path / name.replace(".nc", "_subset.nc").replace(".HDFEOS", "_subset.HDFEOS")
    return shutil.copy(sample, tmp_path / name)


def _write_ceres(path, **global_attributes):
    """Write a netCDF file at path whose only content is the given global attributes."""
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.setncatts(global_attributes)
    return path


def _write_nise(path, core_metadata=None):
    """Write an HDF4 file at path, with the core metadata attribute when given."""
    hdf = SD.SD(str(path), SD.SDC.WRITE | SD.SDC.CREATE)
    try:
        hdf.attr("title").set(SD.SDC.CHAR8, "NISE test file")
        if core_metadata is not None:
            hdf.attr("coremetadata.0").set(SD.SDC.CHAR8, core_metadata)
    finally:
        hdf.end()
    return path


def _write_viirs_sdr(path, collection, granule_versions):
    """Write an HDF5 file at path with one granule dataset per version, in the JPSS IDPS layout.

    A version of None leaves that granule without its N_Algorithm_Version attribute. IDPS stores a string attribute
    as a 1 x 1 array of fixed-length bytes.
    """
    with h5py.File(path, "w") as hdf:
        group = hdf.create_group(f"Data_Products/{collection}")
        group.create_dataset(f"{collection}_Aggr", data=np.zeros(1))
        for number, version in enumerate(granule_versions):
            granule = group.create_dataset(f"{collection}_Gran_{number}", data=np.zeros(1))
            if version is not None:
                granule.attrs["N_Algorithm_Version"] = np.array([[version.encode("ascii")]], dtype="S12")
    return path


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        pytest.param(
            SSF_NAME,
            AncillaryFileMetadata(version="Edition1C", revision=dt.datetime(2026, 7, 30, 15, 51, 2, tzinfo=dt.UTC)),
            id="ssf-date_created",
        ),
        pytest.param(
            CLDPIX_NAME,
            AncillaryFileMetadata(version="1P9test", revision=dt.datetime(2025, 7, 10, 19, 2, 50, tzinfo=dt.UTC)),
            id="cldpix-processTime-as-utc",
        ),
        pytest.param(
            NISE_NAME,
            AncillaryFileMetadata(version="1", revision=dt.datetime(2026, 6, 11, 12, 28, 6, tzinfo=dt.UTC)),
            id="nise-core-metadata",
        ),
    ],
)
def test_read_ancillary_file_metadata_from_sample_granules(fmatch_real_data_path, tmp_path, name, expected):
    """A real CERES SSF, CERES CLDPIX or NISE granule gives its version and its UTC production time."""
    filename = AbstractValidFilename.from_file_path(_upstream_copy(fmatch_real_data_path, tmp_path, name))

    metadata = read_ancillary_file_metadata(filename)

    assert metadata == expected
    assert metadata.revision.tzinfo is dt.UTC


@pytest.mark.parametrize(
    ("name", "collection"),
    [
        pytest.param(SDR_RADIANCE_NAME, "VIIRS-DualGain-Cal-IP", id="radiance"),
        pytest.param(SDR_GEOLOCATION_NAME, "VIIRS-MOD-UNAGG-GEO", id="geolocation"),
    ],
)
def test_read_ancillary_file_metadata_reads_a_viirs_sdr_algorithm_version(tmp_path, name, collection):
    """A VIIRS SDR file's version is read from inside the file, and its revision from its name.

    A VIIRS SDR granule's name carries no version, so without this read the SDC would record the file with none and
    could not tell files made by different algorithm versions apart.

    A small HDF5 file is written in the layout NOAA's VIIRS files use, with one granule dataset whose ``N_Algorithm_Version`` is
    known, once as a radiance file and once as a geolocation file. The result must hold that version, and the
    creation time from the name's ``c`` field as the revision.
    """
    filename = AbstractValidFilename.from_file_path(_write_viirs_sdr(tmp_path / name, collection, ["1.O.000.014"]))

    assert read_ancillary_file_metadata(filename) == AncillaryFileMetadata(
        version="1.O.000.014", revision=SDR_CREATION_TIME
    )


def test_read_ancillary_file_metadata_reads_an_aggregate_whose_granules_agree(tmp_path):
    """A file that aggregates several granules has one version when every granule agrees.

    NOAA's archive can deliver several granules, each a short stretch of the orbit, joined in one file. Such a file
    is still one record with one version, so the read must accept it instead of treating more than one granule as
    an error.

    A file is written with two granule datasets that carry the same ``N_Algorithm_Version``, and the version read
    back must be that value.
    """
    path = _write_viirs_sdr(tmp_path / SDR_RADIANCE_NAME, "VIIRS-DualGain-Cal-IP", ["1.O.000.014", "1.O.000.014"])

    assert read_ancillary_file_metadata(AbstractValidFilename.from_file_path(path)).version == "1.O.000.014"


@pytest.mark.parametrize(
    ("granule_versions", "message"),
    [
        pytest.param([], "no N_Algorithm_Version attribute", id="no-granule-dataset"),
        pytest.param([None], "no N_Algorithm_Version attribute", id="granule-without-the-attribute"),
        pytest.param(["1.O.000.014", None], "no N_Algorithm_Version attribute", id="one-granule-without-it"),
        pytest.param(["1.O.000.014", "1.O.000.015"], "different N_Algorithm_Version values", id="granules-disagree"),
    ],
)
def test_read_ancillary_file_metadata_rejects_a_viirs_sdr_file_without_one_version(tmp_path, granule_versions, message):
    """A VIIRS SDR file that does not give exactly one version is rejected.

    The version recorded for a file decides whether an algorithm may use it. Recording a guess, or the first of two
    different versions, would let the wrong files through without anyone noticing, so the read stops instead.

    Each case writes a file that is missing a version or has two: no granule dataset at all, a granule without the
    attribute, one granule of two without it, and two granules that disagree. Each must raise ``ValueError`` with a
    message that says which of these was found.
    """
    path = _write_viirs_sdr(tmp_path / SDR_RADIANCE_NAME, "VIIRS-DualGain-Cal-IP", granule_versions)

    with pytest.raises(ValueError, match=message):
        read_ancillary_file_metadata(AbstractValidFilename.from_file_path(path))


def test_read_ancillary_file_metadata_rejects_a_viirs_sdr_file_without_data_products(tmp_path):
    """A VIIRS SDR file that holds only its data arrays, with no granule metadata, is rejected.

    This is the shape of the cut-down sample granules kept in this repository's test data. A file like that must
    fail loudly when its version is asked for, so that a subset is never mistaken for a real granule and recorded
    without a version.

    A file is written with an ``All_Data`` group and no ``Data_Products`` group, and reading its metadata must
    raise ``ValueError`` saying there is no ``N_Algorithm_Version`` attribute.
    """
    path = tmp_path / SDR_RADIANCE_NAME
    with h5py.File(path, "w") as hdf:
        hdf.create_group("All_Data/VIIRS-DualGain-Cal-IP_All")

    with pytest.raises(ValueError, match="no N_Algorithm_Version attribute"):
        read_ancillary_file_metadata(AbstractValidFilename.from_file_path(path))


def test_read_ancillary_file_metadata_converts_an_offset_to_utc(tmp_path):
    """A CERES date_created with a non-UTC offset is converted to UTC."""
    path = _write_ceres(tmp_path / SSF_NAME, date_created="2024-08-27T13:46:15-06:00")

    metadata = read_ancillary_file_metadata(AbstractValidFilename.from_file_path(path))

    assert metadata.revision == dt.datetime(2024, 8, 27, 19, 46, 15, tzinfo=dt.UTC)
    assert metadata.revision.tzinfo is dt.UTC


@pytest.mark.parametrize(
    ("name", "attributes", "attribute"),
    [
        pytest.param(SSF_NAME, {"title": "SSF"}, "date_created", id="ssf-missing"),
        pytest.param(SSF_NAME, {"date_created": "yesterday"}, "date_created", id="ssf-unparseable"),
        pytest.param(SSF_NAME, {"date_created": "2024-08-27T19:46:15"}, "date_created", id="ssf-no-zone"),
        pytest.param(CLDPIX_NAME, {"date_created": "2024-08-27T19:46:15Z"}, "processTime", id="cldpix-missing"),
        pytest.param(CLDPIX_NAME, {"processTime": "2025-07-10 19:02:50"}, "processTime", id="cldpix-unparseable"),
    ],
)
def test_read_ancillary_file_metadata_rejects_a_ceres_file_without_its_revision(tmp_path, name, attributes, attribute):
    """A CERES file whose revision attribute is missing or does not parse raises, naming the file and attribute."""
    path = _write_ceres(tmp_path / name, **attributes)

    with pytest.raises(ValueError, match=rf"{name}.*{attribute}"):
        read_ancillary_file_metadata(AbstractValidFilename.from_file_path(path))


@pytest.mark.parametrize(
    ("core_metadata", "attribute"),
    [
        pytest.param(None, "coremetadata.0", id="no-core-metadata"),
        pytest.param(
            NISE_CORE_METADATA.replace("PRODUCTIONDATETIME", "PRODUCTIONTIME"), "PRODUCTIONDATETIME", id="no-revision"
        ),
        pytest.param(NISE_CORE_METADATA.replace("= VERSIONID", "= COLLECTIONVERSION"), "VERSIONID", id="no-version"),
        pytest.param(
            NISE_CORE_METADATA.replace('"2026-06-10T12:28:08.00Z"', '"June 10"'),
            "PRODUCTIONDATETIME",
            id="unparseable-revision",
        ),
    ],
)
def test_read_ancillary_file_metadata_rejects_a_nise_file_without_its_metadata(tmp_path, core_metadata, attribute):
    """A NISE file whose core metadata, VERSIONID or PRODUCTIONDATETIME is missing or does not parse raises."""
    path = _write_nise(tmp_path / NISE_NAME, core_metadata)

    with pytest.raises(ValueError, match=rf"{NISE_NAME}.*{attribute}"):
        read_ancillary_file_metadata(AbstractValidFilename.from_file_path(path))


def test_read_ancillary_file_metadata_reads_the_versionid_not_localversionid(tmp_path):
    """NISE's version is the collection VERSIONID, not the LOCALVERSIONID beside it."""
    path = _write_nise(tmp_path / NISE_NAME, NISE_CORE_METADATA)

    metadata = read_ancillary_file_metadata(AbstractValidFilename.from_file_path(path))

    assert metadata == AncillaryFileMetadata(version="1", revision=dt.datetime(2026, 6, 10, 12, 28, 8, tzinfo=dt.UTC))


def test_read_ancillary_file_metadata_reads_an_s3_file(fmatch_real_data_path, tmp_path, write_file_to_s3):
    """A file on S3 is read through cloudpathlib's local copy."""
    local = _upstream_copy(fmatch_real_data_path, tmp_path, SSF_NAME)
    s3_path = write_file_to_s3(local, f"s3://ancillary-bucket/CERES-NOAA20-SSF/{SSF_NAME}")

    metadata = read_ancillary_file_metadata(AbstractValidFilename.from_file_path(s3_path))

    assert metadata.revision == dt.datetime(2026, 7, 30, 15, 51, 2, tzinfo=dt.UTC)
