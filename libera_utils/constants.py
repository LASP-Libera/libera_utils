"""Constants module used throughout the libera_utils package"""

import warnings
from datetime import UTC, datetime, timedelta
from enum import IntEnum, StrEnum
from typing import Union

from libera_utils.aws.constants import LiberaAccountSuffix, LiberaDataBucketName

# Shared ECR repository name for the calibration combiner steps (radiometer and camera).
CAL_RAD_SHARED_ECR_NAME = "cal-rad-docker-repo"

# Shared ECR repository name for the L1A processing steps, one image for every APID.
L1A_SHARED_ECR_NAME = "l1a-docker-repo"

# Shared state machine the L1A processing steps run on. libera_cdk names a shared state machine's Step Function
# "<shared state machine>-processing-step-function", so every L1A processing step's step_function_name is
# "l1a-processing-step-function".
L1A_SHARED_STATE_MACHINE = "l1a"


class ManifestType(StrEnum):
    """Enumerated legal manifest type values"""

    INPUT = "INPUT"
    input = INPUT
    OUTPUT = "OUTPUT"
    output = OUTPUT


class DataLevel(StrEnum):
    """Data product level

    ``AUX`` holds non-leveled products the SDC produces. ``ANC`` holds ancillary inputs produced outside the SDC
    and ingested from their upstream providers.
    """

    L0 = "L0"
    SPICE = "SPICE"
    CAL = "CAL"
    L1A = "L1A"
    L1B = "L1B"
    L2 = "L2"
    AUX = "AUX"
    ANC = "ANC"

    @property
    def archive_bucket_name(self) -> str:
        """Gets the archive bucket name for the data level.

        Notes
        -----
        This does not include any account suffix, which must be added separately.
        """
        match self.value:
            case "L0":
                return f"{LiberaDataBucketName.L0_ARCHIVE_BUCKET}"
            case "L1A":
                return f"{LiberaDataBucketName.L1A_ARCHIVE_BUCKET}"
            case "L1B":
                return f"{LiberaDataBucketName.L1B_ARCHIVE_BUCKET}"
            case "L2":
                return f"{LiberaDataBucketName.L2_ARCHIVE_BUCKET}"
            case "SPICE":
                return f"{LiberaDataBucketName.SPICE_ARCHIVE_BUCKET}"
            case "AUX":
                return f"{LiberaDataBucketName.AUXILIARY_ARCHIVE_BUCKET}"
            case "CAL":
                return f"{LiberaDataBucketName.CALIBRATION_ARCHIVE_BUCKET}"
            case "ANC":
                return f"{LiberaDataBucketName.ANCILLARY_ARCHIVE_BUCKET}"
            case _:
                raise ValueError(f"Unknown data level {self.value}")


class PartitionScheme(StrEnum):
    """How a data product's files are partitioned, which decides how each file is named, archived and keyed.

    A partition holds one logical file. A newer revision of that file, such as an L0 gap fill, is a new
    materialization of the same partition, not a second partition. Every data product filename class gives its
    file's partition key as ``partition_key``, a string in the scheme's ``key_format``.

    - TWO_HOUR: L0 files, one per two-hour chunk. An EDOS PDS file's name carries no chunk start, so its
      ``partition_key`` is None and the chunk start comes from its Construction Record. The Construction Record
      (PDS-CR) holds no packets: it has no partition key and is not a Dagster asset. A ground-test capture
      (LiberaGroundCcsdsFilename) is a file of its APID's L0 product, named by its two-hour bin start, which is its
      key.
    - HOURLY: each file holds one UTC hour of data, keyed by the start of that hour. The CERES SSF and CLDPIX files
      (CeresFilename) are hourly; they are still archived under the UTC day of that hour.
    - DAILY: each file holds data for one applicable date, which is its key. Its filename carries the time range of
      its data, and it is archived under that date. A Libera product is named by LiberaDataProductFilename.
    - EVENT: each file holds one calibration event, the TRIMMED or CAL product of a calibration ObsID, keyed by the
      event's UTC start to the second. Named by LiberaDataProductFilename and archived under the UTC day of its
      ``utc_start``. An ObsID that recurs within a day has one file, and one key, per occurrence.
    - VERSION: each file is valid over more than one day (indefinitely until the next version update). Its filename
      carries no time range, it is archived once under its product ID and version, and its key is its version in
      PEP 440 form. A Libera product is named by LiberaVersionPartitionedDataProductFilename. An external ancillary
      product with this scheme (IGBP and the land/ocean mask) is named by AncillaryVersionArchiveFilename: one
      SDC-named zip per version, whose files keep their providers' names, archived under its version and production
      date and keyed by its version as named.

    A new scheme needs:

    - a member here, and its format in ``key_format``;
    - ``partition_key`` in every filename class that names products of the scheme;
    - if the SDC writes products of the scheme, an entry in
      ``libera_utils.io.filenaming.PARTITION_SCHEME_FILENAME_CLASSES`` and the arguments
      ``LiberaDataProductDefinition.generate_data_product_filename`` builds for that class;
    - in libera_cdk, a partitions definition in ``libera_dagster/partitions.py`` that uses ``key_format``, and a
      selection rule in the Manifest Creator.
    """

    TWO_HOUR = "TWO_HOUR"
    HOURLY = "HOURLY"
    DAILY = "DAILY"
    EVENT = "EVENT"
    VERSION = "VERSION"

    @property
    def key_format(self) -> str | None:
        """The ``strftime`` format of a partition key in this scheme, which is the Dagster partition key.

        DAILY and HOURLY are the defaults of Dagster's ``DailyPartitionsDefinition`` (``%Y-%m-%d``) and
        ``HourlyPartitionsDefinition`` (``%Y-%m-%d-%H:%M``). Dagster has no two-hour definition, so a libera_cdk
        ``TimeWindowPartitionsDefinition`` for TWO_HOUR passes this format. EVENT is the ``utc_start`` format of a
        Libera data product filename, ``libera_utils.time.PRINTABLE_TS_FORMAT``. All key times are UTC.

        Returns
        -------
        str | None
            The format, or None for VERSION, whose key is the PEP 440 version string rather than a time.
        """
        return _PARTITION_KEY_FORMATS[self]


_PARTITION_KEY_FORMATS: dict[PartitionScheme, str | None] = {
    PartitionScheme.TWO_HOUR: "%Y-%m-%d-%H:%M",
    PartitionScheme.HOURLY: "%Y-%m-%d-%H:%M",
    PartitionScheme.DAILY: "%Y-%m-%d",
    PartitionScheme.EVENT: "%Y%m%dT%H%M%S",
    PartitionScheme.VERSION: None,
}


def format_coverage_key(instant: datetime) -> str:
    """Format an instant as the timestamp of a File Metadata ``COVERAGE#`` sort key.

    Every stored ``COVERAGE#`` timestamp is written in this one format, so that string order is time order and a
    window query's ``BETWEEN`` bounds compare correctly: UTC, ``YYYY-MM-DDTHH:MM:SS`` zero-padded, with fractional
    seconds (``.ffffff``) only when the instant has them, and no zone suffix. A query bound may be any prefix of
    this format, since a shorter bound sorts before every key it begins. The ``COVERAGE#`` prefix is the caller's.

    Parameters
    ----------
    instant : datetime.datetime
        A timezone-aware instant, in any zone.

    Returns
    -------
    str
        The UTC timestamp, e.g. ``2026-03-14T00:10:00`` or ``2026-03-14T00:10:00.500000``

    Raises
    ------
    ValueError
        If ``instant`` is naive, since its zone, and so its UTC time, is unknown.
    """
    if instant.utcoffset() is None:
        raise ValueError(
            f"{instant!r} has no time zone, so its UTC time is unknown. Pass a timezone-aware datetime, such as one "
            "with tzinfo=datetime.UTC."
        )
    return instant.astimezone(UTC).replace(tzinfo=None).isoformat()


# Upper bounds on one L0 file's effective span (see DataProductIdentifier.longest_file_span). The three JPSS-1 SC-POS
# test PDS files in tests/test_data/packets hold 1 h 59 min 59.1 s of data time each, under 2 h 10 min. WFOV science
# data time can lag its packet time, so WFOV-SCI-PDS is given 3 h.
_L0_LONGEST_FILE_SPAN = timedelta(hours=2, minutes=10)
# TODO[LIBSDC-957]: set from the longest data-time span measured in WFOV-SCI PDS files
_WFOV_SCI_LONGEST_FILE_SPAN = timedelta(hours=3)


class DataProductIdentifier(StrEnum):
    """Enumeration of data product canonical IDs used in AWS resource naming.

    These IDs refer to the data products (files) themselves, NOT the processing steps (since processing steps
    may produce multiple products). The string values are the product names used in filenames.

    Ancillary (``DataLevel.ANC``) values follow the pattern ``<SOURCE>-<PRODUCT>``: SOURCE is the mission or dataset
    family the product belongs to (``CERES``, ``ERA5``, ``MODIS``, ``VIIRS``), or the distributing provider where no
    mission name fits (``NSIDC``), and PRODUCT names the product within it, led by the observing platform where the
    upstream product is made per platform, e.g. ``CERES-NOAA20-SSF``, ``ERA5-PRESSURE-LEVEL``, ``VIIRS-NOAA20-AOD``.

    Each member is defined as a tuple: (product_name, data_level[, partition_scheme[, longest_file_span]])

    - product_name: The string value used in filenames and AWS resources
    - data_level: The DataLevel enum value indicating the processing level
    - partition_scheme: The PartitionScheme of the product's files. Omitted, and therefore PartitionScheme.DAILY,
      for a daily product.
    - longest_file_span: For an L0 product other than the Construction Record, the longest effective span (data time
      for a data-time-indexed APID, packet time otherwise) one of its files holds, as a ``datetime.timedelta``.
      Omitted, and therefore None, for every other product.

    Example:
        >>> product = DataProductIdentifier.l1b_rad
        >>> str(product)  # Returns "RAD-4CH"
        >>> product.data_level  # Returns DataLevel.L1B
        >>> product.data_level.archive_bucket_name  # Returns "libera-l1b-data"

    When adding new products:
        1. Add the enum member with its product name and DataLevel, and its PartitionScheme as a third element when
           it is not PartitionScheme.DAILY: TWO_HOUR for an L0 product, EVENT for a calibration ObsID's TRIMMED and
           CAL products. An L0 product other than the Construction Record also takes its longest file span.
        2. No need to update any lookup dictionaries - metadata is embedded!
    """

    _level: DataLevel
    _partition_scheme: PartitionScheme
    _longest_file_span: timedelta | None

    def __new__(  # type: ignore
        cls,
        value: str,
        level: DataLevel = None,
        partition_scheme: PartitionScheme = PartitionScheme.DAILY,
        longest_file_span: timedelta | None = None,
    ):
        """Create a new DataProductIdentifier with embedded metadata.

        Parameters
        ----------
        value : str
            The string value for this data product (used in filenames)
        level : DataLevel
            The processing level for this data product
        partition_scheme : PartitionScheme
            How the product's files are partitioned. Default PartitionScheme.DAILY.
        longest_file_span : datetime.timedelta | None
            The longest span of data time one file of an L0 product holds. Default None.

        Raises
        ------
        ValueError
            If `value` is not uppercase.
        """
        if value != value.upper():
            raise ValueError(
                f"Invalid Data Product ID. Data products are identified by uppercase hyphenated strings. Got {value}."
            )
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj._level = level
        obj._partition_scheme = partition_scheme
        obj._longest_file_span = longest_file_span
        return obj

    # L0 2hr PDS Products (Binary CCSDS)
    # ==================================
    # PDS Construction Record (metadata file)
    l0_pds_cr = ("PDS-CR", DataLevel.L0, PartitionScheme.TWO_HOUR)
    # PDS data files (contain CCSDS packets for a single APID), and the demuxed ground-test captures of the same APID
    # (TVAC/DITL/ISTR/IOV, LiberaGroundCcsdsFilename)
    # NOTE: These names are derived directly from the packet names used by Libera FSW (see LiberaApid)
    # JPSS spacecraft position (attitude quaternions and ephemeris coordinates) in 1Hz packets with 1 sample per packet for 1Hz samples
    l0_jpss_sc_pos_pds = ("SC-POS-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    # Radiometer (4 bands) sample data in 4Hz packets with 50 samples per packet for 200Hz samples
    l0_icie_rad_sample_pds = ("RAD-SAMPLE-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    # Camera science
    l0_icie_wfov_sci_pds = ("WFOV-SCI-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _WFOV_SCI_LONGEST_FILE_SPAN)
    # Azimuth and Elevation encoder sample data in 4Hz packets with 50 samples per packet for 200Hz samples
    l0_icie_axis_sample_pds = ("AXIS-SAMPLE-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_pev_sw_stat_pds = ("PEV-SW-STAT-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_pec_sw_stat_pds = ("PEC-SW-STAT-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_sw_stat_pds = ("SW-STAT-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_seq_hk_pds = ("SEQ-HK-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_fp_hk_pds = ("FP-HK-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_log_msg_pds = ("LOG-MSG-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    # Radiometer (4 bands) stream data in 10Hz packets with 100 samples per packet for 1kHz samples
    l0_icie_rad_full_pds = ("RAD-FULL-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_axis_hk_pds = ("AXIS-HK-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_wfov_hk_pds = ("WFOV-HK-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    # Internal cal radiometer used in SW cal in 10Hz packets with 100 samples per packet for 1kHz samples
    l0_icie_cal_full_pds = ("CAL-FULL-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    # Internal cal radiometer used in SW cal in 4Hz packets with 50 samples per packet for 200Hz samples
    l0_icie_cal_sample_pds = ("CAL-SAMPLE-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_wfov_resp_pds = ("WFOV-RESP-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_crit_hk_pds = ("CRIT-HK-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_nom_hk_pds = ("NOM-HK-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_ana_hk_pds = ("ANA-HK-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)
    l0_icie_temp_hk_pds = ("TEMP-HK-PDS", DataLevel.L0, PartitionScheme.TWO_HOUR, _L0_LONGEST_FILE_SPAN)

    # L1A 24hr Decoded Packet Products
    # ================================
    l1a_jpss_sc_pos_decoded = ("SC-POS-DECODED", DataLevel.L1A)
    l1a_icie_rad_sample_decoded = ("RAD-SAMPLE-DECODED", DataLevel.L1A)
    l1a_icie_wfov_sci_decoded = ("WFOV-SCI-DECODED", DataLevel.L1A)
    l1a_icie_axis_sample_decoded = ("AXIS-SAMPLE-DECODED", DataLevel.L1A)
    l1a_pev_sw_stat_decoded = ("PEV-SW-STAT-DECODED", DataLevel.L1A)
    l1a_pec_sw_stat_decoded = ("PEC-SW-STAT-DECODED", DataLevel.L1A)
    l1a_icie_sw_stat_decoded = ("SW-STAT-DECODED", DataLevel.L1A)
    l1a_icie_seq_hk_decoded = ("SEQ-HK-DECODED", DataLevel.L1A)
    l1a_icie_fp_hk_decoded = ("FP-HK-DECODED", DataLevel.L1A)
    l1a_icie_log_msg_decoded = ("LOG-MSG-DECODED", DataLevel.L1A)
    l1a_icie_rad_full_decoded = ("RAD-FULL-DECODED", DataLevel.L1A)
    l1a_icie_axis_hk_decoded = ("AXIS-HK-DECODED", DataLevel.L1A)
    l1a_icie_wfov_hk_decoded = ("WFOV-HK-DECODED", DataLevel.L1A)
    l1a_icie_cal_full_decoded = ("CAL-FULL-DECODED", DataLevel.L1A)
    l1a_icie_cal_sample_decoded = ("CAL-SAMPLE-DECODED", DataLevel.L1A)
    l1a_icie_wfov_resp_decoded = ("WFOV-RESP-DECODED", DataLevel.L1A)
    l1a_icie_crit_hk_decoded = ("CRIT-HK-DECODED", DataLevel.L1A)
    l1a_icie_nom_hk_decoded = ("NOM-HK-DECODED", DataLevel.L1A)
    l1a_icie_ana_hk_decoded = ("ANA-HK-DECODED", DataLevel.L1A)
    l1a_icie_temp_hk_decoded = ("TEMP-HK-DECODED", DataLevel.L1A)

    # Calibration event TRIMMED NOM-HK products (one per calibration ObsID, 1:1 with its CAL product)
    # One file per calibration event: the day's NOM-HK subset to that event's time range.
    # Produced by L1A processing; the input of the event's calibration combiner step.
    # ===============================================================================================
    # Gain and Detector Noise Calibration (ObsIDs 506-512, 515-516)
    l1a_icie_nom_hk_gain_test_phase_0_trimmed = (
        "NOM-HK-GAIN-TEST-PHASE-0-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_gain_test_phase_1_trimmed = (
        "NOM-HK-GAIN-TEST-PHASE-1-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_gain_test_phase_2_trimmed = (
        "NOM-HK-GAIN-TEST-PHASE-2-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_gain_test_phase_3_trimmed = (
        "NOM-HK-GAIN-TEST-PHASE-3-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_gain_test_phase_4_trimmed = (
        "NOM-HK-GAIN-TEST-PHASE-4-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_gain_test_phase_5_trimmed = (
        "NOM-HK-GAIN-TEST-PHASE-5-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_gain_trimmed = ("NOM-HK-GAIN-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_detector_noise_full_trimmed = (
        "NOM-HK-DETECTOR-NOISE-FULL-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_detector_noise_sample_trimmed = (
        "NOM-HK-DETECTOR-NOISE-SAMPLE-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    # Shortwave LED Calibration (ObsIDs 256-261)
    l1a_icie_nom_hk_swc_365nm_trimmed = ("NOM-HK-SWC-365NM-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_swc_405nm_trimmed = ("NOM-HK-SWC-405NM-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_swc_520nm_trimmed = ("NOM-HK-SWC-520NM-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_swc_635nm_trimmed = ("NOM-HK-SWC-635NM-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_swc_840nm_trimmed = ("NOM-HK-SWC-840NM-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_swc_1550nm_trimmed = ("NOM-HK-SWC-1550NM-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    # Longwave Blackbody Calibration (ObsIDs 320-324)
    l1a_icie_nom_hk_lwc_310k_trimmed = ("NOM-HK-LWC-310K-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_lwc_320k_trimmed = ("NOM-HK-LWC-320K-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_lwc_335k_trimmed = ("NOM-HK-LWC-335K-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_lwc_300k_trimmed = ("NOM-HK-LWC-300K-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_lwc_305k_trimmed = ("NOM-HK-LWC-305K-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    # Solar Diffuser Calibration — Face 1 / primary (ObsIDs 384-387)
    l1a_icie_nom_hk_solar_ssw_pri_trimmed = ("NOM-HK-SOLAR-SSW-PRI-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_solar_tot_pri_trimmed = ("NOM-HK-SOLAR-TOT-PRI-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_solar_lw_pri_trimmed = ("NOM-HK-SOLAR-LW-PRI-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_solar_sw_pri_trimmed = ("NOM-HK-SOLAR-SW-PRI-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    # Solar Diffuser Calibration — Face 2 / secondary (ObsIDs 388-391)
    l1a_icie_nom_hk_solar_ssw_sec_trimmed = ("NOM-HK-SOLAR-SSW-SEC-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_solar_tot_sec_trimmed = ("NOM-HK-SOLAR-TOT-SEC-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_solar_lw_sec_trimmed = ("NOM-HK-SOLAR-LW-SEC-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_solar_sw_sec_trimmed = ("NOM-HK-SOLAR-SW-SEC-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    # Solar Diffuser Calibration — Face 3 / tertiary (ObsIDs 392-395)
    l1a_icie_nom_hk_solar_ssw_ter_trimmed = ("NOM-HK-SOLAR-SSW-TER-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_solar_tot_ter_trimmed = ("NOM-HK-SOLAR-TOT-TER-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_solar_lw_ter_trimmed = ("NOM-HK-SOLAR-LW-TER-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_solar_sw_ter_trimmed = ("NOM-HK-SOLAR-SW-TER-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    # Lunar Calibration (ObsIDs 448-449)
    l1a_icie_nom_hk_lunar_south_pole_trimmed = ("NOM-HK-LUNAR-SOUTH-POLE-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_lunar_north_pole_trimmed = ("NOM-HK-LUNAR-NORTH-POLE-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    # Camera calibration events (WFOV ObsIDs)
    l1a_icie_nom_hk_ct_video_6min_trimmed = ("NOM-HK-CT-VIDEO-6MIN-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_ct_video_12min_trimmed = ("NOM-HK-CT-VIDEO-12MIN-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_ct_video_18min_trimmed = ("NOM-HK-CT-VIDEO-18MIN-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_raps_video_6min_trimmed = ("NOM-HK-RAPS-VIDEO-6MIN-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_raps_video_12min_trimmed = ("NOM-HK-RAPS-VIDEO-12MIN-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_raps_video_18min_trimmed = ("NOM-HK-RAPS-VIDEO-18MIN-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_darks_of_darks_trimmed = ("NOM-HK-DARKS-OF-DARKS-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_led_of_dark_trimmed = ("NOM-HK-LED-OF-DARK-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    l1a_icie_nom_hk_nominal_darks_trimmed = ("NOM-HK-NOMINAL-DARKS-TRIMMED", DataLevel.L1A, PartitionScheme.EVENT)
    # VIIRS lunar cal (ObsIDs 513-514, registered separately on RAD and WFOV)
    l1a_icie_nom_hk_rad_viirs_lunar_pos_start_trimmed = (
        "NOM-HK-RAD-VIIRS-LUNAR-POS-START-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_rad_viirs_lunar_neg_start_trimmed = (
        "NOM-HK-RAD-VIIRS-LUNAR-NEG-START-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_wfov_viirs_lunar_pos_start_trimmed = (
        "NOM-HK-WFOV-VIIRS-LUNAR-POS-START-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )
    l1a_icie_nom_hk_wfov_viirs_lunar_neg_start_trimmed = (
        "NOM-HK-WFOV-VIIRS-LUNAR-NEG-START-TRIMMED",
        DataLevel.L1A,
        PartitionScheme.EVENT,
    )

    # Calibration Event Products (one product per radiometer / camera calibration ObsID)
    # ==================================================================================
    # Gain and Detector Noise Calibration (ObsIDs 506-512, 515-516)
    cal_gain_test_phase_0 = ("GAIN-TEST-PHASE-0", DataLevel.CAL, PartitionScheme.EVENT)
    cal_gain_test_phase_1 = ("GAIN-TEST-PHASE-1", DataLevel.CAL, PartitionScheme.EVENT)
    cal_gain_test_phase_2 = ("GAIN-TEST-PHASE-2", DataLevel.CAL, PartitionScheme.EVENT)
    cal_gain_test_phase_3 = ("GAIN-TEST-PHASE-3", DataLevel.CAL, PartitionScheme.EVENT)
    cal_gain_test_phase_4 = ("GAIN-TEST-PHASE-4", DataLevel.CAL, PartitionScheme.EVENT)
    cal_gain_test_phase_5 = ("GAIN-TEST-PHASE-5", DataLevel.CAL, PartitionScheme.EVENT)
    cal_gain = ("GAIN", DataLevel.CAL, PartitionScheme.EVENT)
    cal_detector_noise_full = ("DETECTOR-NOISE-FULL", DataLevel.CAL, PartitionScheme.EVENT)
    cal_detector_noise_sample = ("DETECTOR-NOISE-SAMPLE", DataLevel.CAL, PartitionScheme.EVENT)
    # Shortwave LED Calibration (ObsIDs 256-261)
    cal_swc_365nm = ("SWC-365NM", DataLevel.CAL, PartitionScheme.EVENT)
    cal_swc_405nm = ("SWC-405NM", DataLevel.CAL, PartitionScheme.EVENT)
    cal_swc_520nm = ("SWC-520NM", DataLevel.CAL, PartitionScheme.EVENT)
    cal_swc_635nm = ("SWC-635NM", DataLevel.CAL, PartitionScheme.EVENT)
    cal_swc_840nm = ("SWC-840NM", DataLevel.CAL, PartitionScheme.EVENT)
    cal_swc_1550nm = ("SWC-1550NM", DataLevel.CAL, PartitionScheme.EVENT)
    # Longwave Blackbody Calibration (ObsIDs 320-324)
    cal_lwc_310k = ("LWC-310K", DataLevel.CAL, PartitionScheme.EVENT)
    cal_lwc_320k = ("LWC-320K", DataLevel.CAL, PartitionScheme.EVENT)
    cal_lwc_335k = ("LWC-335K", DataLevel.CAL, PartitionScheme.EVENT)
    cal_lwc_300k = ("LWC-300K", DataLevel.CAL, PartitionScheme.EVENT)
    cal_lwc_305k = ("LWC-305K", DataLevel.CAL, PartitionScheme.EVENT)
    # Solar Diffuser Calibration — Face 1 / primary (ObsIDs 384-387)
    cal_solar_ssw_pri = ("SOLAR-SSW-PRI", DataLevel.CAL, PartitionScheme.EVENT)
    cal_solar_tot_pri = ("SOLAR-TOT-PRI", DataLevel.CAL, PartitionScheme.EVENT)
    cal_solar_lw_pri = ("SOLAR-LW-PRI", DataLevel.CAL, PartitionScheme.EVENT)
    cal_solar_sw_pri = ("SOLAR-SW-PRI", DataLevel.CAL, PartitionScheme.EVENT)
    # Solar Diffuser Calibration — Face 2 / secondary (ObsIDs 388-391)
    cal_solar_ssw_sec = ("SOLAR-SSW-SEC", DataLevel.CAL, PartitionScheme.EVENT)
    cal_solar_tot_sec = ("SOLAR-TOT-SEC", DataLevel.CAL, PartitionScheme.EVENT)
    cal_solar_lw_sec = ("SOLAR-LW-SEC", DataLevel.CAL, PartitionScheme.EVENT)
    cal_solar_sw_sec = ("SOLAR-SW-SEC", DataLevel.CAL, PartitionScheme.EVENT)
    # Solar Diffuser Calibration — Face 3 / tertiary (ObsIDs 392-395)
    cal_solar_ssw_ter = ("SOLAR-SSW-TER", DataLevel.CAL, PartitionScheme.EVENT)
    cal_solar_tot_ter = ("SOLAR-TOT-TER", DataLevel.CAL, PartitionScheme.EVENT)
    cal_solar_lw_ter = ("SOLAR-LW-TER", DataLevel.CAL, PartitionScheme.EVENT)
    cal_solar_sw_ter = ("SOLAR-SW-TER", DataLevel.CAL, PartitionScheme.EVENT)
    # Lunar Calibration (ObsIDs 448-449)
    cal_lunar_south_pole = ("LUNAR-SOUTH-POLE", DataLevel.CAL, PartitionScheme.EVENT)
    cal_lunar_north_pole = ("LUNAR-NORTH-POLE", DataLevel.CAL, PartitionScheme.EVENT)
    # Camera calibration events (WFOV ObsIDs)
    cal_ct_video_6min = ("CT-VIDEO-6MIN", DataLevel.CAL, PartitionScheme.EVENT)
    cal_ct_video_12min = ("CT-VIDEO-12MIN", DataLevel.CAL, PartitionScheme.EVENT)
    cal_ct_video_18min = ("CT-VIDEO-18MIN", DataLevel.CAL, PartitionScheme.EVENT)
    cal_raps_video_6min = ("RAPS-VIDEO-6MIN", DataLevel.CAL, PartitionScheme.EVENT)
    cal_raps_video_12min = ("RAPS-VIDEO-12MIN", DataLevel.CAL, PartitionScheme.EVENT)
    cal_raps_video_18min = ("RAPS-VIDEO-18MIN", DataLevel.CAL, PartitionScheme.EVENT)
    cal_darks_of_darks = ("DARKS-OF-DARKS", DataLevel.CAL, PartitionScheme.EVENT)
    cal_led_of_dark = ("LED-OF-DARK", DataLevel.CAL, PartitionScheme.EVENT)
    cal_nominal_darks = ("NOMINAL-DARKS", DataLevel.CAL, PartitionScheme.EVENT)
    # VIIRS lunar cal (ObsIDs 513-514, registered separately on RAD and WFOV)
    cal_rad_viirs_lunar_pos_start = ("RAD-VIIRS-LUNAR-POS-START", DataLevel.CAL, PartitionScheme.EVENT)
    cal_rad_viirs_lunar_neg_start = ("RAD-VIIRS-LUNAR-NEG-START", DataLevel.CAL, PartitionScheme.EVENT)
    cal_wfov_viirs_lunar_pos_start = ("WFOV-VIIRS-LUNAR-POS-START", DataLevel.CAL, PartitionScheme.EVENT)
    cal_wfov_viirs_lunar_neg_start = ("WFOV-VIIRS-LUNAR-NEG-START", DataLevel.CAL, PartitionScheme.EVENT)
    # SPICE kernels
    # =============
    spice_az_ck = ("AZROT-CK", DataLevel.SPICE)
    spice_el_ck = ("ELSCAN-CK", DataLevel.SPICE)
    spice_jpss_ck = ("JPSS-CK", DataLevel.SPICE)
    spice_jpss_spk = ("JPSS-SPK", DataLevel.SPICE)

    # L1B Products
    # ============
    l1b_rad = ("RAD-4CH", DataLevel.L1B)
    l1b_cam = ("CAM", DataLevel.L1B)

    # L2 Products using Libera camera data for cloud fraction
    # ========================================================
    l2_unf_rad_cam = ("UNF-RAD-CAM", DataLevel.L2)  # unfiltered radiances using Libera camera data for cloud fraction
    l2_cf_cam = ("CF-CAM", DataLevel.L2)  # cloud fraction on the radiometer timescale
    l2_cf_cam_camtime = ("CF-CAM-CAMTIME", DataLevel.L2)  # cloud fraction on the camera timescale
    l2_nb_bb_cam_camtime = (
        "NB-BB-CAM-CAMTIME",
        DataLevel.L2,
    )  # narrowband to broadband radiances for camera pseudo-footprints
    l2_toa_flux_cam = (
        "TOA-FLUX-CAM",
        DataLevel.L2,
    )  # ERBE-like TOA SSW irradiance using Libera camera data for cloud fraction

    # Auxiliary Products using Libera camera data for cloud fraction
    # ============================================================
    aux_fmatch_cam = ("FMATCH-CAM", DataLevel.AUX)  # Footprint matching using Libera camera data for cloud fraction
    aux_fmatch_cam_camtime = (
        "FMATCH-CAM-CAMTIME",
        DataLevel.AUX,
    )  # Footprint matching using Libera camera data for cloud fraction on the camera timescale
    aux_scene_id_cam = ("SCENE-ID-CAM", DataLevel.AUX)  # Scene IDs using Libera camera data for cloud fraction
    aux_scene_id_cam_camtime = (
        "SCENE-ID-CAM-CAMTIME",
        DataLevel.AUX,
    )  # Scene IDs using Libera camera data for cloud fraction on the camera timescale
    aux_adm_stats_cam = (
        "ADM-STATS-CAM",
        DataLevel.AUX,
    )  # ERBE-like ADM daily binned statistics using Libera camera data for cloud fraction
    aux_adm_cam = (
        "ADM-CAM",
        DataLevel.AUX,
        PartitionScheme.VERSION,
    )  # ERBE-like ADMs using Libera camera data for cloud fraction

    # L2 Products using RBSP + VIIRS data for cloud properties
    # ========================================================
    l2_unf_rad_imager = (
        "UNF-RAD-IMAGER",
        DataLevel.L2,
    )  # unfiltered radiances using RBSP + VIIRS imager data for cloud properties
    l2_comp_flux = (
        "COMP-FLUX",
        DataLevel.L2,
    )  # Computed surface fluxes using RBSP + VIIRS imager data for cloud properties
    l2_nb_bb_imager_camtime = (
        "NB-BB-IMAGER-CAMTIME",
        DataLevel.L2,
    )  # narrowband to broadband radiances for imager pseudo-footprints
    l2_toa_flux_imager = (
        "TOA-FLUX-IMAGER",
        DataLevel.L2,
    )  # TRMM-like + ERBE-like TOA SSW irradiance using RBSP + VIIRS imager data for cloud properties

    # Auxiliary Products using RBSP + VIIRS data for cloud properties
    # ============================================================
    aux_fmatch_imager = (
        "FMATCH-IMAGER",
        DataLevel.AUX,
    )  # Footprint matching using RBSP + VIIRS imager data for cloud properties
    aux_fmatch_imager_camtime = (
        "FMATCH-IMAGER-CAMTIME",
        DataLevel.AUX,
    )  # Footprint matching using RBSP + VIIRS imager data for cloud properties on the camera timescale
    aux_scene_id_imager = (
        "SCENE-ID-IMAGER",
        DataLevel.AUX,
    )  # Scene IDs (incl. TRMM) from the FMATCH-IMAGER (RBSP + VIIRS imager cloud properties)
    aux_scene_id_imager_camtime = (
        "SCENE-ID-IMAGER-CAMTIME",
        DataLevel.AUX,
    )  # Scene IDs using RBSP + VIIRS imager data for cloud properties on the camera timescale
    aux_adm_stats_imager = (
        "ADM-STATS-IMAGER",
        DataLevel.AUX,
    )  # TRMM-like + ERBE-like ADM daily binned statistics using RBSP + VIIRS imager data for cloud properties
    aux_adm_imager = (
        "ADM-IMAGER",
        DataLevel.AUX,
        PartitionScheme.VERSION,
    )  # TRMM-like + ERBE-like ADMs using RBSP + VIIRS imager data for cloud properties

    # Ancillary Products: externally produced inputs, ingested from their upstream providers
    # ======================================================================================
    # Each comment names the distributing provider and the upstream product.
    # NASA Langley ASDC, CERES Cloud Pixel L2 imager-resolution cloud retrievals (CER_CLDPIX, NOAA-20 FM6)
    anc_ceres_noaa20_cldpix = ("CERES-NOAA20-CLDPIX", DataLevel.ANC, PartitionScheme.HOURLY)
    # NASA Langley ASDC, CERES Single Scanner Footprint L2 TOA and surface fluxes and clouds (CER_SSF, NOAA-20 FM6)
    anc_ceres_noaa20_ssf = ("CERES-NOAA20-SSF", DataLevel.ANC, PartitionScheme.HOURLY)
    # NSIDC, EASE-Grid 2.0 Land-Ocean-Coastline-Ice Masks (NSIDC-0609)
    anc_nsidc_land_ocean_mask = ("NSIDC-LAND-OCEAN-MASK", DataLevel.ANC, PartitionScheme.VERSION)
    # NSIDC, Near-real-time Ice and Snow Extent from AMSR2 (NISE_A2)
    anc_nsidc_ice_snow = ("NSIDC-ICE-SNOW", DataLevel.ANC)
    # LP DAAC, MODIS land cover type with the IGBP classification (MCD12Q1)
    anc_modis_igbp = ("MODIS-IGBP", DataLevel.ANC, PartitionScheme.VERSION)
    # ECMWF Copernicus Climate Data Store, ERA5 hourly data on pressure levels, ERA5T preliminary data included
    # (reanalysis-era5-pressure-levels)
    anc_era5_pressure_level = ("ERA5-PRESSURE-LEVEL", DataLevel.ANC)
    # ECMWF Copernicus Climate Data Store, ERA5 hourly data on single levels, ERA5T preliminary data included
    # (reanalysis-era5-single-levels)
    anc_era5_single_level = ("ERA5-SINGLE-LEVEL", DataLevel.ANC)
    # LAADS DAAC, NOAA-20 VIIRS L3 Deep Blue daily aerosol optical depth (AERDB_D3_VIIRS_NOAA20)
    anc_viirs_noaa20_aod = ("VIIRS-NOAA20-AOD", DataLevel.ANC)
    # LP DAAC, NOAA-20 VIIRS L3 BRDF/Albedo model parameters, daily CMG (VJ143C1)
    anc_viirs_noaa20_brdf = ("VIIRS-NOAA20-BRDF", DataLevel.ANC)
    # LAADS DAAC, NOAA-20 VIIRS L3 daily cloud properties (CLDPROP_D3_VIIRS_NOAA20)
    anc_viirs_noaa20_cloud_properties = ("VIIRS-NOAA20-CLOUD-PROPERTIES", DataLevel.ANC)
    # NOAA CLASS, unaggregated NOAA-20 VIIRS M-band SDR radiances (IVCDB, VIIRS-DualGain-Cal-IP) with their
    # unaggregated geolocation (ICDBG, VIIRS-MOD-UNAGG-GEO)
    anc_viirs_noaa20_m4_sdr = ("VIIRS-NOAA20-M4-SDR", DataLevel.ANC)

    @property
    def product_name(self) -> str:
        """Get the name formatted for AWS resources for this data product

        The name is used to create AWS resources that are specific to the data product.
        This is an alias to the string value for compatibility.
        """
        return str(self)

    @property
    def data_level(self) -> DataLevel:
        """Get the processing level for this data product.

        Returns
        -------
        DataLevel
            The processing level of this data product
        """
        return self._level

    @property
    def partition_scheme(self) -> PartitionScheme:
        """Get how this data product's files are partitioned.

        Returns
        -------
        PartitionScheme
            TWO_HOUR for an L0 product, HOURLY for the CERES SSF and CLDPIX products, EVENT for a calibration
            ObsID's TRIMMED and CAL products, VERSION for a version-partitioned product, DAILY otherwise
        """
        return self._partition_scheme

    @property
    def longest_file_span(self) -> timedelta | None:
        """Get the longest effective span one file of this product holds.

        The effective span is data time for a data-time-indexed APID
        (``libera_utils.l1a.data_time_extractors.is_data_time_indexed_apid``) and packet time otherwise, the span a
        file's ``COVERAGE#`` record holds. It bounds how far before a window the L0 coverage window query looks for
        files that reach into it.

        Returns
        -------
        datetime.timedelta | None
            The span for an L0 product other than the Construction Record, which holds no packets; None otherwise
        """
        return self._longest_file_span

    @property
    def associated_apid(self) -> Union["LiberaApid", None]:
        """Get the associated LiberaApid for L0 and L1A data products.

        This relies on the strict naming convention that the packet name is part of the L0 and L1A data product ID name.

        Returns
        -------
        LiberaApid | None
            The associated LiberaApid for L0 and L1A data products, or None if not applicable
        """
        if self.data_level not in (DataLevel.L0, DataLevel.L1A):
            return None

        for apid in LiberaApid:
            # Use the naming convention for L1a products and APID packet names to determine the APID associated with
            # an L1A file
            if apid.name in self.name.lower():
                return apid

        return None

    def get_partial_archive_bucket_name(self) -> str:
        """Gets the archive bucket name from the data product identifier .

        Buckets are named according to the level of data they are storing and which account they are in. This is
        expected to be used by the L2 developers who will most commonly be working with the stage account.

        Returns
        -------
        str
            The name of the archive bucket for this data product without an account suffix
        """
        warnings.warn("Use DataProductIdentifier.level.archive_bucket_name instead", DeprecationWarning)
        return self.data_level.archive_bucket_name


class ProcessingStepIdentifier(StrEnum):
    """Enumeration of processing step IDs used in AWS resource naming and processing orchestration.

    In orchestration code, these are used as "NodeID" values to identify processing steps:
        The processing_step_node_id values used in libera_cdk deployment of processing steps
        and the node names in processing_system_dag.json must match these.

    They must also be passed to the ecr_upload module called by some libera_cdk integration tests.

    The string values are the processing step names used in orchestration.

    Each member is defined as a tuple: (step_name, products_list[, shared_ecr_name[, shared_state_machine]])
    - step_name: The string value used in orchestration and AWS resources
    - products_list: List of DataProductIdentifier members that this step produces
    - shared_ecr_name: Optional ECR repository name shared by multiple steps (e.g. cal-rad steps)
    - shared_state_machine: Optional name of a state machine shared by multiple steps (e.g. the L1A steps)

    Example:
        >>> step = ProcessingStepIdentifier.l1b_rad
        >>> str(step)  # Returns "l1b-rad"
        >>> step.products  # Returns [DataProductIdentifier.l1b_rad]
        >>> step.level  # Returns DataLevel.L1B (derived from products)

    When adding new processing steps:
        1. Add the enum member with its step name and list of produced products
        2. Optionally pass a shared ECR name when multiple steps use one image repository
        3. Optionally pass a shared state machine name when multiple steps run on one state machine
        4. No need to update any lookup dictionaries - relationships are embedded!
    """

    _products: list["DataProductIdentifier"]
    _shared_ecr_name: str | None
    _shared_state_machine: str | None

    def __new__(
        cls,
        value: str,
        products: list[DataProductIdentifier] | None = None,
        shared_ecr_name: str | None = None,
        shared_state_machine: str | None = None,
    ):  # type: ignore
        """Create a new ProcessingStepIdentifier with embedded metadata.

        Parameters
        ----------
        value : str
            The string value for this processing step (used in orchestration)
        products : list, optional
            List of DataProductIdentifier members that this step produces
        shared_ecr_name : str, optional
            Shared ECR repository name. When set, ``ecr_name`` returns this value
            instead of ``{step}-docker-repo``.
        shared_state_machine : str, optional
            Name of the state machine the step shares with other steps. When set,
            ``step_function_name`` is built from this name instead of the step's.
        """
        if value != value.lower():
            raise ValueError(
                f"Invalid Processing Step ID. Processing Steps are identified by lowercase hyphenated strings. Got {value}."
            )
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj._products = products or []
        obj._shared_ecr_name = shared_ecr_name
        obj._shared_state_machine = shared_state_machine
        return obj

    # L1A processing steps: one per APID, all on one image and one state machine. Each writes its APID's
    # DECODED day product; l1a-nom-hk also writes the day's TRIMMED NOM-HK products (libera_utils.l1a.l1a_algorithm).
    l1a_sc_pos = (
        "l1a-sc-pos",
        [DataProductIdentifier.l1a_jpss_sc_pos_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )
    l1a_rad_sample = (
        "l1a-rad-sample",
        [DataProductIdentifier.l1a_icie_rad_sample_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )
    l1a_wfov_sci = (
        "l1a-wfov-sci",
        [DataProductIdentifier.l1a_icie_wfov_sci_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )
    l1a_axis_sample = (
        "l1a-axis-sample",
        [DataProductIdentifier.l1a_icie_axis_sample_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )
    l1a_nom_hk = (
        "l1a-nom-hk",
        [DataProductIdentifier.l1a_icie_nom_hk_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )
    l1a_pev_sw_stat = (
        "l1a-pev-sw-stat",
        [DataProductIdentifier.l1a_pev_sw_stat_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )
    l1a_pec_sw_stat = (
        "l1a-pec-sw-stat",
        [DataProductIdentifier.l1a_pec_sw_stat_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )
    l1a_rad_full = (
        "l1a-rad-full",
        [DataProductIdentifier.l1a_icie_rad_full_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )
    l1a_cal_full = (
        "l1a-cal-full",
        [DataProductIdentifier.l1a_icie_cal_full_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )
    l1a_cal_sample = (
        "l1a-cal-sample",
        [DataProductIdentifier.l1a_icie_cal_sample_decoded],
        L1A_SHARED_ECR_NAME,
        L1A_SHARED_STATE_MACHINE,
    )

    # SPICE processing steps
    spice_azel = ("spice-azel", [DataProductIdentifier.spice_az_ck, DataProductIdentifier.spice_el_ck])
    spice_jpss = ("spice-jpss", [DataProductIdentifier.spice_jpss_ck, DataProductIdentifier.spice_jpss_spk])

    # L1B processing steps
    l1b_rad = ("l1b-rad", [DataProductIdentifier.l1b_rad])
    l1b_cam = ("l1b-cam", [DataProductIdentifier.l1b_cam])

    # Calibration combiner steps: one step per CAL product, all sharing one ECR repository.
    # Each consumes the TRIMMED NOM-HK product of its ObsID (data/obsid_registry.csv) and the
    # DAILY L1A and SPICE inputs listed for it in data/cal_combiner_inputs.csv.
    # Gain and Detector Noise Calibration (ObsIDs 506-512, 515-516)
    cal_combine_gain_test_phase_0 = (
        "cal-combine-gain-test-phase-0",
        [DataProductIdentifier.cal_gain_test_phase_0],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_gain_test_phase_1 = (
        "cal-combine-gain-test-phase-1",
        [DataProductIdentifier.cal_gain_test_phase_1],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_gain_test_phase_2 = (
        "cal-combine-gain-test-phase-2",
        [DataProductIdentifier.cal_gain_test_phase_2],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_gain_test_phase_3 = (
        "cal-combine-gain-test-phase-3",
        [DataProductIdentifier.cal_gain_test_phase_3],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_gain_test_phase_4 = (
        "cal-combine-gain-test-phase-4",
        [DataProductIdentifier.cal_gain_test_phase_4],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_gain_test_phase_5 = (
        "cal-combine-gain-test-phase-5",
        [DataProductIdentifier.cal_gain_test_phase_5],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_gain = (
        "cal-combine-gain",
        [DataProductIdentifier.cal_gain],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_detector_noise_full = (
        "cal-combine-detector-noise-full",
        [DataProductIdentifier.cal_detector_noise_full],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_detector_noise_sample = (
        "cal-combine-detector-noise-sample",
        [DataProductIdentifier.cal_detector_noise_sample],
        CAL_RAD_SHARED_ECR_NAME,
    )
    # Shortwave LED Calibration (ObsIDs 256-261)
    cal_combine_swc_365nm = (
        "cal-combine-swc-365nm",
        [DataProductIdentifier.cal_swc_365nm],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_swc_405nm = (
        "cal-combine-swc-405nm",
        [DataProductIdentifier.cal_swc_405nm],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_swc_520nm = (
        "cal-combine-swc-520nm",
        [DataProductIdentifier.cal_swc_520nm],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_swc_635nm = (
        "cal-combine-swc-635nm",
        [DataProductIdentifier.cal_swc_635nm],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_swc_840nm = (
        "cal-combine-swc-840nm",
        [DataProductIdentifier.cal_swc_840nm],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_swc_1550nm = (
        "cal-combine-swc-1550nm",
        [DataProductIdentifier.cal_swc_1550nm],
        CAL_RAD_SHARED_ECR_NAME,
    )
    # Longwave Blackbody Calibration (ObsIDs 320-324)
    cal_combine_lwc_310k = (
        "cal-combine-lwc-310k",
        [DataProductIdentifier.cal_lwc_310k],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_lwc_320k = (
        "cal-combine-lwc-320k",
        [DataProductIdentifier.cal_lwc_320k],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_lwc_335k = (
        "cal-combine-lwc-335k",
        [DataProductIdentifier.cal_lwc_335k],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_lwc_300k = (
        "cal-combine-lwc-300k",
        [DataProductIdentifier.cal_lwc_300k],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_lwc_305k = (
        "cal-combine-lwc-305k",
        [DataProductIdentifier.cal_lwc_305k],
        CAL_RAD_SHARED_ECR_NAME,
    )
    # Solar Diffuser Calibration — Face 1 / primary (ObsIDs 384-387)
    cal_combine_solar_ssw_pri = (
        "cal-combine-solar-ssw-pri",
        [DataProductIdentifier.cal_solar_ssw_pri],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_solar_tot_pri = (
        "cal-combine-solar-tot-pri",
        [DataProductIdentifier.cal_solar_tot_pri],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_solar_lw_pri = (
        "cal-combine-solar-lw-pri",
        [DataProductIdentifier.cal_solar_lw_pri],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_solar_sw_pri = (
        "cal-combine-solar-sw-pri",
        [DataProductIdentifier.cal_solar_sw_pri],
        CAL_RAD_SHARED_ECR_NAME,
    )
    # Solar Diffuser Calibration — Face 2 / secondary (ObsIDs 388-391)
    cal_combine_solar_ssw_sec = (
        "cal-combine-solar-ssw-sec",
        [DataProductIdentifier.cal_solar_ssw_sec],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_solar_tot_sec = (
        "cal-combine-solar-tot-sec",
        [DataProductIdentifier.cal_solar_tot_sec],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_solar_lw_sec = (
        "cal-combine-solar-lw-sec",
        [DataProductIdentifier.cal_solar_lw_sec],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_solar_sw_sec = (
        "cal-combine-solar-sw-sec",
        [DataProductIdentifier.cal_solar_sw_sec],
        CAL_RAD_SHARED_ECR_NAME,
    )
    # Solar Diffuser Calibration — Face 3 / tertiary (ObsIDs 392-395)
    cal_combine_solar_ssw_ter = (
        "cal-combine-solar-ssw-ter",
        [DataProductIdentifier.cal_solar_ssw_ter],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_solar_tot_ter = (
        "cal-combine-solar-tot-ter",
        [DataProductIdentifier.cal_solar_tot_ter],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_solar_lw_ter = (
        "cal-combine-solar-lw-ter",
        [DataProductIdentifier.cal_solar_lw_ter],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_solar_sw_ter = (
        "cal-combine-solar-sw-ter",
        [DataProductIdentifier.cal_solar_sw_ter],
        CAL_RAD_SHARED_ECR_NAME,
    )
    # Lunar Calibration (ObsIDs 448-449)
    cal_combine_lunar_south_pole = (
        "cal-combine-lunar-south-pole",
        [DataProductIdentifier.cal_lunar_south_pole],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_lunar_north_pole = (
        "cal-combine-lunar-north-pole",
        [DataProductIdentifier.cal_lunar_north_pole],
        CAL_RAD_SHARED_ECR_NAME,
    )
    # Camera calibration events (WFOV ObsIDs)
    cal_combine_ct_video_6min = (
        "cal-combine-ct-video-6min",
        [DataProductIdentifier.cal_ct_video_6min],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_ct_video_12min = (
        "cal-combine-ct-video-12min",
        [DataProductIdentifier.cal_ct_video_12min],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_ct_video_18min = (
        "cal-combine-ct-video-18min",
        [DataProductIdentifier.cal_ct_video_18min],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_raps_video_6min = (
        "cal-combine-raps-video-6min",
        [DataProductIdentifier.cal_raps_video_6min],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_raps_video_12min = (
        "cal-combine-raps-video-12min",
        [DataProductIdentifier.cal_raps_video_12min],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_raps_video_18min = (
        "cal-combine-raps-video-18min",
        [DataProductIdentifier.cal_raps_video_18min],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_darks_of_darks = (
        "cal-combine-darks-of-darks",
        [DataProductIdentifier.cal_darks_of_darks],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_led_of_dark = (
        "cal-combine-led-of-dark",
        [DataProductIdentifier.cal_led_of_dark],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_nominal_darks = (
        "cal-combine-nominal-darks",
        [DataProductIdentifier.cal_nominal_darks],
        CAL_RAD_SHARED_ECR_NAME,
    )
    # VIIRS lunar cal (ObsIDs 513-514, registered separately on RAD and WFOV)
    cal_combine_rad_viirs_lunar_pos_start = (
        "cal-combine-rad-viirs-lunar-pos-start",
        [DataProductIdentifier.cal_rad_viirs_lunar_pos_start],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_rad_viirs_lunar_neg_start = (
        "cal-combine-rad-viirs-lunar-neg-start",
        [DataProductIdentifier.cal_rad_viirs_lunar_neg_start],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_wfov_viirs_lunar_pos_start = (
        "cal-combine-wfov-viirs-lunar-pos-start",
        [DataProductIdentifier.cal_wfov_viirs_lunar_pos_start],
        CAL_RAD_SHARED_ECR_NAME,
    )
    cal_combine_wfov_viirs_lunar_neg_start = (
        "cal-combine-wfov-viirs-lunar-neg-start",
        [DataProductIdentifier.cal_wfov_viirs_lunar_neg_start],
        CAL_RAD_SHARED_ECR_NAME,
    )

    # L2 processing steps — camera cloud fraction track
    l2_unf_rad_cam = ("l2-unf-rad-cam", [DataProductIdentifier.l2_unf_rad_cam])
    l2_cf_cam = ("l2-cf-cam", [DataProductIdentifier.l2_cf_cam])
    l2_cf_cam_camtime = ("l2-cf-cam-camtime", [DataProductIdentifier.l2_cf_cam_camtime])
    l2_nb_bb_cam_camtime = ("l2-nb-bb-cam-camtime", [DataProductIdentifier.l2_nb_bb_cam_camtime])
    l2_toa_flux_cam = ("l2-toa-flux-cam", [DataProductIdentifier.l2_toa_flux_cam])

    # L2 processing steps — RBSP + VIIRS imager track
    l2_unf_rad_imager = ("l2-unf-rad-imager", [DataProductIdentifier.l2_unf_rad_imager])
    l2_comp_flux = ("l2-comp-flux", [DataProductIdentifier.l2_comp_flux])
    l2_nb_bb_imager_camtime = ("l2-nb-bb-imager-camtime", [DataProductIdentifier.l2_nb_bb_imager_camtime])
    l2_toa_flux_imager = ("l2-toa-flux-imager", [DataProductIdentifier.l2_toa_flux_imager])

    # AUX processing steps — camera cloud fraction track
    aux_fmatch_cam = ("aux-fmatch-cam", [DataProductIdentifier.aux_fmatch_cam])
    aux_fmatch_cam_camtime = ("aux-fmatch-cam-camtime", [DataProductIdentifier.aux_fmatch_cam_camtime])
    aux_scene_id_cam = ("aux-scene-id-cam", [DataProductIdentifier.aux_scene_id_cam])
    aux_scene_id_cam_camtime = ("aux-scene-id-cam-camtime", [DataProductIdentifier.aux_scene_id_cam_camtime])
    aux_adm_stats_cam = ("aux-adm-stats-cam", [DataProductIdentifier.aux_adm_stats_cam])
    aux_adm_cam = ("aux-adm-cam", [DataProductIdentifier.aux_adm_cam])

    # AUX processing steps — RBSP + VIIRS imager track
    aux_fmatch_imager = ("aux-fmatch-imager", [DataProductIdentifier.aux_fmatch_imager])
    aux_fmatch_imager_camtime = ("aux-fmatch-imager-camtime", [DataProductIdentifier.aux_fmatch_imager_camtime])
    aux_scene_id_imager = ("aux-scene-id-imager", [DataProductIdentifier.aux_scene_id_imager])
    aux_scene_id_imager_camtime = ("aux-scene-id-imager-camtime", [DataProductIdentifier.aux_scene_id_imager_camtime])
    aux_adm_stats_imager = ("aux-adm-stats-imager", [DataProductIdentifier.aux_adm_stats_imager])
    aux_adm_imager = ("aux-adm-imager", [DataProductIdentifier.aux_adm_imager])

    @property
    def processing_step_name(self) -> str:
        """Get the name formatted for AWS resources for this processing step

        The name is used to create AWS resources that are specific to the processing step.
        This is an alias to the string value for compatibility.
        """
        return str(self)

    @property
    def products(self) -> list["DataProductIdentifier"]:
        """Get the list of data products produced by this processing step.

        Returns
        -------
        list[DataProductIdentifier]
            List of data products produced by this processing step
        """
        return self._products

    @property
    def level(self) -> DataLevel:
        """Get the processing level of the products produced by this step

        Raises
        ------
        ValueError
            If the step produces no products or produces products of multiple levels
        """
        products = self.products
        if not products:
            raise ValueError(f"Processing step {self} produces no products - this is a configuration error")

        levels = {product.data_level for product in products}
        if len(levels) > 1:
            raise ValueError(f"Processing step {self} produces products of multiple levels: {levels}")
        return levels.pop()

    @property
    def step_function_name(self) -> str:
        """Get the name formatted for the step function for this processing step

        The step function name is used to create a step function that orchestrates the processing step. A step on a
        shared state machine takes that state machine's name, so every step sharing it has the same step function.

        Returns
        -------
        str
            ``{shared state machine}-processing-step-function`` for a step with a shared state machine, otherwise
            ``{step}-processing-step-function``.
        """
        name = self._shared_state_machine if self._shared_state_machine is not None else str(self)
        return f"{name.replace('_', '-')}-processing-step-function"

    @property
    def policy_name(self) -> str:
        """Get the name formatted IAM policy for this processing step

        The policy name is used to create an IAM policy that grants permissions to the aspects of the processing step.
        """
        spaced = str(self).replace("-", " ").replace("-", " ").lower()
        separate = spaced.split(" ")
        capitalized = [s.capitalize() for s in separate]
        return "LiberaSDC".join(capitalized) + "DevPolicy"

    @property
    def ecr_name(self) -> str | None:
        """Get the manually-configured ECR name for this processing step

        We name our ECRs in CDK because they are one of the few resources that humans will need to interact
        with on a regular basis.

        Returns the step's ``shared_ecr_name`` when it has one, otherwise ``{step}-docker-repo``.
        """
        if self._shared_ecr_name is not None:
            return self._shared_ecr_name
        return f"{str(self)}-docker-repo"

    @property
    def l2_team_iam_role(self) -> str | None:
        """Get the L2 Team IAM role name permitted to push this algorithm's image to its ECR repo.

        L2 (and ADM) algorithms are owned by an L2 team whose IAM role grants ECR push permissions for that
        algorithm. The role name is unqualified by IAM path (e.g. ``"L2-CloudFraction"``); callers prepend the
        shared L2 developer path prefix.

        Returns
        -------
        str | None
            The L2 Team IAM role name, or None for steps not owned by an L2 team (e.g. SPICE, L1B, and SDC
            intermediate steps).
        """
        return _L2_TEAM_IAM_ROLE_BY_STEP.get(self)

    def get_archive_bucket_name(
        self, account_suffix: str | LiberaAccountSuffix = LiberaAccountSuffix.STAGE
    ) -> str | None:
        """Gets the archive bucket name for this processing step.

        Buckets are named according to the level of data they are storing and which account they are in. This is
        expected to be used by the L2 developers who will most commonly be working with the stage account.

        Parameters
        ----------
        account_suffix : str | LiberaAccountSuffix, optional
            Account suffix for the bucket name, by default LiberaAccountSuffix.STAGE (stage account).
            Can be a string like "-test" for custom testing scenarios.

        Returns
        -------
        str
            The name of the archive bucket for this processing step
        """
        level = self.level
        if level is None:
            return None
        return level.archive_bucket_name + str(account_suffix)

    @classmethod
    def from_data_product(cls, data_product: DataProductIdentifier) -> Union["ProcessingStepIdentifier", None]:  # noqa: UP007
        """Get the ProcessingStepIdentifier that produces the given DataProductIdentifier

        Parameters
        ----------
        data_product : DataProductIdentifier
            The data product to find the processing step for

        Returns
        -------
        ProcessingStepIdentifier or None
            The processing step that produces this data product, or None when no deployed step
            declares it.
        """
        for step in cls:
            if data_product in step.products:
                return step
        return None


# Maps L2 (and ADM) processing steps to the name of the L2 Team IAM role permitted to push that algorithm's image
# to its ECR repo. Sibling steps share a team's role (e.g. both cloud-fraction steps -> L2-CloudFraction). Steps not
# listed here are not owned by an L2 team. Exposed via ProcessingStepIdentifier.l2_team_iam_role.
_L2_TEAM_IAM_ROLE_BY_STEP: dict[ProcessingStepIdentifier, str] = {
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


class LiberaApid(IntEnum):
    """APIDs for packets

    The enum names here should be of the form <packet-source>_<system>_<contents>.
    e.g. for icie_rad_sample: packet_source is Libera "ICIE", the system is the "Radiometers", and the contents is radiometer "Samples".

    Notes
    -----
    This is useful for identifying the data product type from the APID in an L0 filename.

    The enum names (e.g. icie_seq_hk) for Libera packets here should be precisely the
    packet names used in FSW documents and packet definitions.
    """

    # JPSS spacecraft packet, not generated by Libera
    jpss_sc_pos = 11

    # Libera packets. Enum names are uppercased versions of the FSW
    pev_sw_stat = 1000
    pec_sw_stat = 1002
    icie_sw_stat = 1013
    icie_seq_hk = 1017
    icie_fp_hk = 1019
    icie_log_msg = 1026
    icie_rad_full = 1035
    icie_rad_sample = 1036
    icie_axis_hk = 1037
    icie_wfov_hk = 1038
    icie_wfov_sci = 1040
    icie_cal_full = 1043
    icie_cal_sample = 1044
    icie_axis_sample = 1048
    icie_wfov_resp = 1049
    icie_crit_hk = 1051
    icie_nom_hk = 1057
    icie_ana_hk = 1059
    icie_temp_hk = 1060

    @property
    def data_product_id(self) -> DataProductIdentifier:
        """Get the DataProductIdentifier for L0 PDS files with this APID

        This relies on the strict naming convention that the packet name is part of the L0 data product ID name
        """
        l0_dpis = (dpi for dpi in DataProductIdentifier if dpi.data_level == DataLevel.L0)
        for dpi in l0_dpis:
            if self.name in dpi.name:
                return dpi
        raise ValueError(
            f"Unable to find PDS DataProductIdentifier associated with {self}. This may mean the DPI enum name does not match our convention."
        )
