# File Naming

The Libera Utils `Filename` classes allow reliable file naming, checking, and path management to support conformity
with the Libera filenaming conventions. Each type of filename contains regex that validates every definition or update
of the internally tracked filename string. These classes transparently support both S3 paths and local filepaths,
including dynamic switching between the two, to simplify the transition between local development environments and AWS.

Full specifics including all available file naming classes are available [in the filenaming API documentation here](../api-doc/generated/libera_utils.io.filenaming.rst)

## Data Product Filename Convention

Libera data products (L1A, L1B, L2, CAL, and SPICE kernels) are named:

```text
LIBERA_{data_level}_{product_name}_{version}_{utc_start}_{utc_end}_{revision}.{extension}
LIBERA_L1B_RAD-4CH_V1-2-3_20270102T112233_20270102T122233_R20270103T080910123456.nc
```

| Part           | Example                  | Meaning                                                                          |
| -------------- | ------------------------ | -------------------------------------------------------------------------------- |
| `data_level`   | `L1B`                    | String value of `DataLevel`                                                      |
| `product_name` | `RAD-4CH`                | String value of `DataProductIdentifier`                                          |
| `version`      | `V1-2-3` or `V1-2-3RC1`  | Algorithm semantic version, `VM-m-p` with an optional release candidate suffix   |
| `utc_start`    | `20270102T112233`        | First timestamp of the data in the file                                          |
| `utc_end`      | `20270102T122233`        | Last timestamp of the data in the file                                           |
| `revision`     | `R20270103T080910123456` | UTC creation time of the file, `R` + `YYYYMMDDTHHMMSS` + microseconds (`ffffff`) |
| `extension`    | `nc`                     | `nc` for NetCDF-4 products, `bsp` for SPKs, `bc` for CKs                         |

Build filenames with `LiberaDataProductFilename.from_filename_parts` rather than hand-crafting strings. Only the
product, version, and time range are required; the revision defaults to the current UTC time at the call:

```python
from datetime import datetime, timezone
from libera_utils.io.filenaming import LiberaDataProductFilename

fn = LiberaDataProductFilename.from_filename_parts(
    product_name="RAD-4CH",
    version="1.2.3",  # semantic versions are converted to V1-2-3
    utc_start=datetime(2027, 1, 2, 11, 22, 33, tzinfo=timezone.utc),
    utc_end=datetime(2027, 1, 2, 12, 22, 33, tzinfo=timezone.utc),
)
parts = fn.filename_parts
assert parts.revision.tzinfo is not None  # creation time as a UTC datetime
assert fn.applicable_date.isoformat() == "2027-01-02"  # midpoint of the time range
assert fn.ummg_metadata_filename.name.endswith(".cmr.json")  # companion UMM-G metadata filename
```

`applicable_date` is the UTC date a file is archived under (`archive_prefix`). It is the date of the
midpoint of the time range, except for a calibration event file (a calibration ObsID's TRIMMED or
CAL product, which holds one event), which is dated by the day its `utc_start` falls on. See
[the ObsID Registry page](obsid_registry.md#calibration-event-files).

## Ancillary Product Filenames

External ancillary products (`DataLevel.ANC`) are ingested under the names their upstream providers give them, so
their classes parse those names and do not build them. ERA5 is the exception: the SDC names its CDS downloads.
`AbstractValidFilename.from_file_path` recognizes every form below.

| Class                             | Products                                                                 | Form                                                                                           | `version`                                                          | `revision`                                    | Partition key              | Coverage (`utc_start` / `utc_end`)               |
| --------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | --------------------------------------------- | -------------------------- | ------------------------------------------------ |
| `CeresFilename`                   | `CERES-NOAA20-SSF`, `CERES-NOAA20-CLDPIX`                                | `CER_SSF_NOAA20-FM6-VIIRS_Edition1C_101103.2023010100.nc`                                      | Production strategy (`Edition1C`, `1P9test`)                       | None: the production time is in the file      | The granule's start hour   | The hour                                         |
| `ModisViirsDailyFilename`         | `VIIRS-NOAA20-AOD`, `VIIRS-NOAA20-CLOUD-PROPERTIES`, `VIIRS-NOAA20-BRDF` | `AERDB_D3_VIIRS_NOAA20.A2026270.021.2026274001051.nc`                                          | Collection (`021`)                                                 | The production time (`2026274001051`)         | The `A` (acquisition) date | The applicable day                               |
| `ViirsSdrFilename`                | `VIIRS-NOAA20-M4-SDR` (`IVCDB_`), `VIIRS-NOAA20-MOD-GEO` (`ICDBG_`)      | `IVCDB_j01_d20241002_t1244587_e1246229_b67009_c20241004192414197049_oebc_ops.h5` (or `ICDBG_`) | None: the name carries no version; the file gives one              | The creation time (`c` field)                 | The `d` (start) date       | The start and stop times (`t`, `e`)              |
| `NsidcNiseFilename`               | `NSIDC-ICE-SNOW`                                                         | `NISE_AMSR2_20260610.HDFEOS`                                                                   | None: `VERSIONID` is in the file                                   | None: `PRODUCTIONDATETIME` is in the file     | The date in the name       | The applicable day                               |
| `AncillaryVersionArchiveFilename` | `MODIS-IGBP`, `NSIDC-LAND-OCEAN-MASK`                                    | `MODIS-IGBP_061_2024_R20261020T120000000000.zip`                                               | IGBP: the year its map describes (`2024`); mask: its version (`1`) | The `R` field, when the SDC built the archive | The version                | IGBP: the year its map describes; mask: None     |
| `Era5Filename`                    | `ERA5-PRESSURE-LEVEL`, `ERA5-SINGLE-LEVEL`                               | `ECMWF_ERA5-SINGLE-LEVEL_ERA5T_20250101T000000_20250102T000000_R20251028T120000000000.nc`      | Stream: `ERA5` (final) or `ERA5T` (preliminary)                    | The `R` field, when the SDC named the file    | Date of `utc_start`        | The first hourly step to one hour after the last |

The CERES and VIIRS forms fix the NOAA-20 platform their products name: other platforms' files are rejected.

A file's coverage, `filename_parts.utc_start` and `utc_end`, is the UTC period the file can be used for, not the
span of the data that went into it, so the BRDF composite covers one day, its `A` date, although it is computed from
several days of data. Every class ends that period exclusively, at the first instant after it:

| Product                                         | Coverage                                                                        | End       |
| ----------------------------------------------- | ------------------------------------------------------------------------------- | --------- |
| CERES SSF, CLDPIX                               | The hour, to the start of the next hour                                         | Exclusive |
| VIIRS AOD, cloud properties                     | The `A` (acquisition) date, 00:00 UTC, to the next day                          | Exclusive |
| VJ143C1 BRDF                                    | Its `A` (acquisition) date, 00:00 UTC, to the next day                          | Exclusive |
| NISE                                            | The date in the name, to the next day                                           | Exclusive |
| VIIRS M4 radiance or M-band geolocation granule | Its start and stop times (`t`, `e`); a stop before the start is on the next day | Exclusive |
| ERA5                                            | The first hourly step to one hour after the last, such as 00:00 to the next day | Exclusive |
| IGBP version archive                            | The year its map describes, from 1 January, 00:00 UTC, to the next 1 January    | Exclusive |
| Land/ocean mask archive                         | None: valid for all time                                                        | None      |

A daily product is archived under `<ProductID>/YYYY/MM/DD` for its applicable date.

### Version archives

IGBP and the land/ocean mask are version-partitioned (`PartitionScheme.VERSION`): neither has a file per day, and
one version is many files. Data acquisition zips every file of one version into one archive before ingest; neither
`s3-utils put` nor the Data Ingester zips or renames a file. The SDC names an IGBP archive
`MODIS-IGBP_<collection>_<map YYYY>_<revision>.zip`, stored under `<ProductID>/<collection>/<map YYYY>`, and a mask
archive `NSIDC-LAND-OCEAN-MASK_<version>_<publication YYYYMMDD>_<revision>.zip`, stored under
`<ProductID>/<version>`:

- `collection` is IGBP's three-digit MCD12Q1 collection (`061`).
- `map YYYY` is the year an IGBP archive's map describes, the year of its tiles' `A` date. An archive holds one map
  year, and that year is its `version` and `partition_key`. It is also its coverage: the map is yearly and describes
  that year's land cover, so it is used for that year's observations whenever it was produced. A map year the
  provider produces again is archived as a newer revision of the same version.
- `version` is the mask's version, and its `partition_key`, which the SDC sets to `1`: NSIDC-0609's version is in
  NSIDC's catalog (version 1 on its landing page), never in a downloaded file, and a later version would most likely
  keep the same grid names.
- `publication YYYYMMDD` is NSIDC-0609's publication date.
- `revision` is the time the SDC built the archive, `R` followed by `YYYYMMDDTHHMMSSffffff`.

For example, `MODIS-IGBP_061_2024_R20261020T120000000000.zip`, version `2024`, is stored under
`MODIS-IGBP/061/2024`, and
`NSIDC-LAND-OCEAN-MASK_1_20000101_R20261020T120000000000.zip` under `NSIDC-LAND-OCEAN-MASK/1`.

The files inside an archive keep their providers' names, in any directory of the zip. Their classes parse those names so
a reader can pick out the files it reads, but a tile or grid is ingested only inside its version archive:
`from_file_path` rejects one with a message naming its version archive.
`AncillaryVersionArchiveFilename.member_filename` parses a file's name with its product's class, gives `None` for a file
not in that form, such as a README or a browse image, and raises `ValueError` for a name in that form whose fields do
not parse.

| Class                        | Product                 | Form                                               | `version`                        |
| ---------------------------- | ----------------------- | -------------------------------------------------- | -------------------------------- |
| `ModisIgbpFilename`          | `MODIS-IGBP`            | `MCD12Q1.A2024001.h21v07.061.2025205222320.hdf`    | Collection (`061`)               |
| `NsidcLandOceanMaskFilename` | `NSIDC-LAND-OCEAN-MASK` | `EASE2_M36km.LOCImask_land50_coast0km.964x406.bin` | `1` (NSIDC-0609 dataset version) |

Only the global (`M`) EASE-Grid 2.0 mask grids are accepted, as `.bin`.

Each ancillary file also gives `partition_key`, `version` and `revision` (see Partition Schemes). Parsed on its own
(`member_filename`), an IGBP tile's `revision` is its production time, and a mask grid's is `None`. A version
archive's `revision` is the `R` time the SDC built the zip, not any tile's time.

Some values are in the file, not its name. `libera_utils.io.ancillary_metadata.read_ancillary_file_metadata` reads
them:

- CERES SSF: the revision, from `date_created`.
- CERES CLDPIX: the revision, from `processTime`, which gives no zone and is read as UTC.
- NISE: the version and the revision, from the core-metadata `VERSIONID` and `PRODUCTIONDATETIME`.
- VIIRS SDR, radiance or geolocation: the version, from the `N_Algorithm_Version` attribute of the file's granule
  datasets (`Data_Products/<collection>/<collection>_Gran_<n>`).

A missing or unparsable value raises `ValueError`, and so does a VIIRS SDR aggregate whose granules give different
versions. A filename class never opens its file.

The ERA5 name follows the Libera data product form: `utc_start` is the first hourly step in the file and `utc_end`
one hour after the last, end exclusive (`YYYYMMDDTHHMMSS`), so a file of a day's 24 steps ends at the next day's
00:00. `revision` is the time the SDC named it, `R` followed by `YYYYMMDDTHHMMSSffffff`.
`Era5Filename.from_filename_parts` builds one.

## Hashing and Equality

All `Filename` classes are hashable and compare equal when their paths are equal, so they can be used as dictionary
keys and set members. Two filenames with the same basename in different directories or buckets are distinct. A
filename's equality check only handles other filenames; for anything else it returns `NotImplemented` and Python
falls back to the other operand, so comparing a filename with a string, `None` or a path is `False`. Reassigning
`path` changes the object's hash, so do not modify a filename that is already a set member or a dictionary key.

## Partition Schemes

Every `DataProductIdentifier` has one `PartitionScheme`, its `partition_scheme`, which decides how its files are
named and archived and what partition each file belongs to. A partition holds one logical file; a newer revision of
that file, such as an L0 gap fill, is a new materialization of the same partition. Every data product filename class
gives three properties, and its `filename_parts` give its coverage:

- `partition_key`: the file's partition, formatted by the scheme's `PartitionScheme.key_format`. It is the file's
  Dagster partition key, so libera_cdk's partitions definitions take their formats from `key_format`. Times are UTC.
- `version`: in PEP 440 form for a Libera product (`V1-2-3RC1` becomes `1.2.3rc1`). An external product's version is
  the provider's version as parsed, in the provider's own form: the CERES production strategy (`Edition1C`), the
  MODIS or VIIRS collection (`021`), the ERA5 stream (`ERA5` or `ERA5T`). An IGBP archive's version is the year
  its map describes (`2024`). The land/ocean mask's is the NSIDC-0609 dataset version `1`, which the SDC records
  because no file carries it. It is `None` for NISE, whose `VERSIONID` is in the file and recorded by the Data
  Ingester, and for a VIIRS SDR granule, whose name carries none. `filename_parts.version` keeps the form in the name.
- `revision`: the UTC time this revision of the file was made, or `None` where the name carries none. For a Libera
  product it is the `R` time; for an external product, the production or creation time its name carries; for L0, the
  EDOS creation time in the name.
- Coverage, `filename_parts.utc_start` and `utc_end`: the period the file can be used for, or `None` for a product
  valid for all time. An L0 file's coverage is its effective span, which comes from its Construction Record and its
  packets, not its name.

| Scheme     | Products                                                                             | Filename class                                                                   | `partition_key` example |
| ---------- | ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- | ----------------------- |
| `TWO_HOUR` | L0                                                                                   | `L0Filename`, `LiberaGroundCcsdsFilename`                                        | `2025-11-14-12:00`      |
| `HOURLY`   | `CERES-NOAA20-SSF`, `CERES-NOAA20-CLDPIX`                                            | `CeresFilename`                                                                  | `2023-01-01-00:00`      |
| `DAILY`    | Any product that is produced daily (most Libera products and some external products) | `LiberaDataProductFilename` and the daily ancillaries                            | `2027-01-02`            |
| `EVENT`    | The TRIMMED and CAL product of each calibration ObsID                                | `LiberaDataProductFilename`                                                      | `20270102T193000`       |
| `VERSION`  | `ADM-CAM`, `ADM-IMAGER`, `MODIS-IGBP`, `NSIDC-LAND-OCEAN-MASK`                       | `LiberaVersionPartitionedDataProductFilename`, `AncillaryVersionArchiveFilename` | `1.2.3`, `2024`, `1`    |

- **TWO_HOUR.** An EDOS PDS name carries no chunk start, so an `L0Filename`'s `partition_key` is `None`: the chunk
  start comes from its Construction Record. Its `revision` is the EDOS creation time in the name. The Construction
  Record (`PDS-CR`) has no partition key and is not a Dagster asset. A ground-test capture is a file of its APID's L0
  product, named by the start of the two-hour bin it was cut from, an even UTC hour, and that bin start is its key;
  `LiberaGroundCcsdsFilename` rejects a name whose time is not a two-hour bin start or whose APID is not a
  `LiberaApid` member. Every L0 product but the Construction Record also has a `longest_file_span`, the longest
  effective span (data time for a data-time-indexed APID, packet time otherwise) one of its files holds, which bounds
  how far back the L0 coverage window query looks. A PDS file is archived under `PDS/<first APID>` and its Construction
  Record under `CR/<first APID>`, the APID as four digits (`PDS/1040`); a ground-test capture under
  `GroundCCSDS/<APID>/YYYY/MM/DD` for its bin start.
- **HOURLY.** A CERES file holds one hour; its key is the start of that hour. It is archived under the UTC day of that
  hour.
- **DAILY.** A daily data product, such as `RAD-4CH`, is named by `LiberaDataProductFilename` with its data level and
  the time range of its data, `LIBERA_<Level>_<ProductID>_V<Version>_<Start>_<End>_R<Revision>.<ext>`. It is
  archived under the date its time range falls on, `<ProductID>/<YYYY>/<MM>/<DD>`, which its `applicable_date`
  property gives and which is its key.
- **EVENT.** A TRIMMED or CAL file holds one calibration event and is named like a daily product. Its key is its
  `utc_start`, so two events of one ObsID on one day have different keys; it is archived under the UTC day of
  `utc_start`.
- **VERSION.** A version-partitioned product, such as an ADM, is valid over more than one day (indefinitely until the
  next version update). A Libera one is named by `LiberaVersionPartitionedDataProductFilename` with its data level
  and no time range, `LIBERA_<Level>_<ProductID>_V<Version>_R<Revision>.nc`, and archived once under
  `<ProductID>/<Version>`, with the version in the form the name carries. It has no `applicable_date`, and the period
  it covers is recorded in the file's variables and metadata. Its key is its PEP 440 version. IGBP and the land/ocean
  mask are ingested as version archives (`AncillaryVersionArchiveFilename`, see Version archives), IGBP keyed by the
  year its map describes, which is also its coverage, and the mask by the version its name carries. A tile or grid
  inside an archive is ingested only as part of it, never on its own. A tile's own name carries its collection, so
  parsed on its own it gives the collection (`061`) as its version and key; a mask grid, whose name carries no
  version, gives the NSIDC-0609 dataset version `1`.

`LiberaDataProductFilename` accepts only DAILY and EVENT products, and `LiberaVersionPartitionedDataProductFilename`
only VERSION products that are not ancillary; each rejects any other product where the name is made.
`filenaming.PARTITION_SCHEME_FILENAME_CLASSES` gives the filename class `write_libera_data_product` uses for each
scheme the SDC writes: DAILY, EVENT and VERSION.

```python
from libera_utils.io import filenaming

adm = filenaming.LiberaVersionPartitionedDataProductFilename.from_filename_parts(
    product_name="ADM-CAM", version="1.2.3"
)
print(adm.path.name)  # LIBERA_AUX_ADM-CAM_V1-2-3_R<revision>.nc
print(adm.archive_prefix)  # ADM-CAM/V1-2-3
print(adm.partition_key)  # 1.2.3

event = filenaming.LiberaDataProductFilename(
    "LIBERA_CAL_SWC-365NM_V1-0-0_20270102T193000_20270102T200000_R20270103T080910123456.nc"
)
print(event.partition_key)  # 20270102T193000
print(event.applicable_date)  # 2027-01-02
```

## File Metadata Records

The Data Ingester records each file in File Metadata as the Filenaming and Partitions design sets out: a base record
keyed by the filename, written at ingest, and, once the file is archived, small searchable records whose sort key
names their query. The filename classes supply what those records hold:

| Filename attribute                                 | Record field                                                                                            |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `data_product_id`                                  | `product-id`                                                                                            |
| `partition_key`                                    | `partition-key`, and the `PARTITION#<partition key>` sort key                                           |
| `version`                                          | `version`: PEP 440 for a Libera product, the provider's form for an external one                        |
| `revision`                                         | `revision`                                                                                              |
| `filename_parts.utc_start` / `utc_end`             | `coverage-start` / `coverage-end`, and the `COVERAGE#<coverage start>` sort key (`format_coverage_key`) |
| `archive_prefix`, through `generate_prefixed_path` | The archived path                                                                                       |

Where the name does not carry a value, it comes from elsewhere: a CERES or NISE file's revision, and a NISE or VIIRS
SDR file's version, from the file itself (`read_ancillary_file_metadata`), and an L0 file's partition key and coverage
from its Construction Record. `libera_utils.constants.format_coverage_key` writes every `COVERAGE#` timestamp in the one
string form whose order is time order.

Every file but a Construction Record gets a `PARTITION#` record. A Libera product gets a `VERSION#` record, and a
Libera file with a time span (daily or event) and an L0 file get a `COVERAGE#` record. The classes give an external
file's partition key, version, revision and coverage; libera_cdk decides which searchable records it gets.

## Working With Paths

Below is an example test using a `LiberaDataProductFilename` instance to manage a filename string, including switching
between S3 and local paths to show the flexibility of the classes.

```python
from pathlib import Path
from cloudpathlib import S3Path
from libera_utils.io import filenaming

p = filenaming.LiberaDataProductFilename(
    'LIBERA_L2_CF-CAM_V1-2-3_20270102T112233_20270102T122233_R20270103T080910123456.nc')
# Add an S3 prefix
p.path = S3Path('s3://bucket') / p.path
assert isinstance(p.path, S3Path)
# Change prefix to local
p.path = Path('/tmp/path') / p.path.name
assert isinstance(p.path, Path)
# Remove basepath altogether
p.path = p.path.name
assert isinstance(p.path, Path)
# Check that providing a bad value for a basepath doesn't pollute the instance's valid path
try:
    p.path = '/bad/prefix' + p.path.name  # The missing / will make this fail regex validation
    raise Exception('The previous line should have raised a ValueError')
except ValueError as e:
    assert "failed validation against regex pattern" in str(e)
assert p.path.name == 'LIBERA_L2_CF-CAM_V1-2-3_20270102T112233_20270102T122233_R20270103T080910123456.nc'
```
