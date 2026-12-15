"""NOAA-20 VIIRS Deep Blue aerosol reader plugin (AOD + aerosol type).

Data source: Deep Blue single-sensor daily Level-3 aerosol product

- Product: AERDB_D3_VIIRS_NOAA20 (Collection 002)
- Format: NetCDF4, **all variables at the root** (no groups)
- Spatial resolution: 1° × 1° (~111 km at equator)
- Grid: 360 × 180 regular lat/lon (global), latitude ASCENDING (−89.5 → 89.5),
  longitude −179.5 → 179.5. Variables are stored in (Latitude, Longitude)
  dimension order, so **no transpose is required**.
- Temporal resolution: Daily composites

What this reader exposes
------------------------
FMATCH-IMAGER carries both **AOD** and **aerosol type**. The single-sensor Deep
Blue granule carries both, so this one reader serves both:

1. ``Optical_Depth_550`` — the daily-mean NOAA-20 VIIRS Deep Blue AOD at 550 nm over land
   and ocean (continuous, ``weighted_mean``), with its standard deviation.
2. ``Aerosol_Type`` — the modal aerosol type over land and ocean (categorical,
   8 classes, ``weighted_mode``), plus three ranked companions
   (``Aerosol_Type_Primary/Secondary/Tertiary``) declared in
   ``ADDITIONAL_PRODUCT_VARIABLES``, mirroring the IGBP reader's ranked scenes.

Aerosol type categories (from the file's ``long_name``)
-------------------------------------------------------
``0`` = dust (land+ocean), ``1`` = smoke, ``2`` = high-altitude smoke,
``3`` = pyrocumulonimbus clouds, ``4`` = non-smoke fine mode,
``5`` = mixed (land+ocean), ``6`` = background (land+ocean maritime),
``7`` = fine dominated.

Why the single-sensor granule (not the GEO-LEO merged one)?
-----------------------------------------------------------
The AOD is written to the FMATCH-IMAGER products, and used by L2 Surface Irradiance algorithms.
The L2 algorithms that read it there need a single, well-characterized VIIRS aerosol source. The
dedicated single-sensor ``AERDB_D3_VIIRS_NOAA20`` Deep Blue granule provides the
NOAA-20 VIIRS Deep Blue 550 nm AOD **and** the aerosol-type field, so both are
sourced from this one authoritative granule. The cross-sensor
``AERDB_D3_GEOLEO_Merged`` granule only re-bundles the per-sensor L3s and its AOD
lacks the aerosol-type field.

NetCDF4 layout (AERDB_D3_VIIRS_NOAA20)
--------------------------------------
Root (no groups)::

  Latitude_1D  (180,)  — 1° bin centers, −89.5 → 89.5 (ascending)
  Longitude_1D (360,)  — 1° bin centers, −179.5 → 179.5
  Aerosol_Optical_Thickness_550_Land_Ocean_Mean (180, 360)  — daily-mean AOD @ 550 nm
  Aerosol_Type_Land_Ocean_Mode                  (180, 360)  — modal aerosol type (0..7)
  Aerosol_Type_Land_Ocean_Histogram    (8, 180, 360)  — per-type counts (not read here)

Each field's own ``_FillValue`` (−999) and ``valid_range`` (AOD ``[0, 10]``, aerosol
type ``[0, 7]``) are read from the file and applied once; values outside them are
NaN. A field without either attribute is rejected.

References
----------
Deep Blue aerosol products:
    https://earthdata.nasa.gov/sensors/viirs  (Deep Blue / SOAR algorithms)
NASA Deep Blue:
    https://deepblue.gsfc.nasa.gov/
File naming:
    AERDB_D3_VIIRS_NOAA20.A{YYYYDDD}.{collection}.{YYYYDDDHHMMSS}.nc
"""

from pathlib import Path

import netCDF4
import numpy as np

from libera_utils.constants import DataProductIdentifier
from libera_utils.footprint_matching.readers._points import read_granule_time_coverage
from libera_utils.footprint_matching.readers.base import StaticReader
from libera_utils.footprint_matching.types import GridSamples, OperationalMode, TimeMatch, VariableSpec

# Root-level coordinate and data variable names in the single-sensor Deep Blue
# L3 granule. (No group navigation: unlike AERDB_D3_GEOLEO_Merged, this product
# stores everything at the root.)
_LAT_VAR: str = "Latitude_1D"
_LON_VAR: str = "Longitude_1D"
# We read the daily *mean* AOD field. The granule also carries Min/Max/Count/
# Standard_Deviation companions; the within-footprint standard deviation is
# produced later by PSF aggregation, so the file's own std field is not read.
_AOD_VARIABLE: str = "Aerosol_Optical_Thickness_550_Land_Ocean_Mean"
# Modal (most-common) aerosol type per 1° cell over land and ocean combined.
_AEROSOL_TYPE_VARIABLE: str = "Aerosol_Type_Land_Ocean_Mode"

# Aerosol type has 8 categories, coded 0..7 (see module docstring). Stored in the
# VariableSpec so the PSF aggregation engine knows how many category bins to
# allocate for the modal / ranked-type histograms.
_N_AEROSOL_TYPES: int = 8


# The products that carry the VIIRS AOD variables.
_MODES: frozenset[OperationalMode] = frozenset({OperationalMode.IMAGER, OperationalMode.IMAGER_CAMTIME})


class VIIRSAODReader(StaticReader):
    """Read NOAA-20 VIIRS Deep Blue AOD + aerosol type from an AERDB_D3_VIIRS_NOAA20 file.

    Loads two variables -- ``Optical_Depth_550`` (continuous) and ``Aerosol_Type``
    (categorical) -- from a single-sensor Deep Blue Level-3 daily file as a
    ``(2, n_lat, n_lon)`` grid stacked in ``VARIABLES`` order. The file is a daily
    mean with no time axis, so the staged day is the time match
    (``TIME_MATCH = DAILY``).

    Class Attributes
    ----------------
    READER_KEY : str
        Registry key ``"VIIRS_AOD"``.
    RESOLUTION_KM : float
        111 km (1° × 1° daily L3 grid resolution at equator).
    VARIABLES : tuple[VariableSpec, ...]
        Two variables: ``Optical_Depth_550`` (``weighted_mean``) and ``Aerosol_Type``
        (``weighted_mode``, 8 categories).
    ADDITIONAL_PRODUCT_VARIABLES : tuple[VariableSpec, ...]
        Three ranked aerosol-type outputs (primary/secondary/tertiary), derived
        during PSF aggregation like IGBP's ranked scenes.
    GRANULE_DATE_WINDOW : np.timedelta64
        0 days: the reader reads the one daily composite of the input's day, so only a
        granule overlapping the input's footprint times is accepted.

    Parameters
    ----------
    file_paths : Sequence[Path]
        The one AERDB_D3_VIIRS_NOAA20 NetCDF4 file for the processing day.
    """

    READER_KEY: str = "VIIRS_AOD"
    PRODUCT_ID: DataProductIdentifier = DataProductIdentifier.anc_viirs_aod
    # Deep Blue single-sensor product for VIIRS aboard NOAA-20 (JPSS-1).
    # TODO[LIBSDC-899]: once NOAA-22 VIIRS data is available, map its upstream name to this product in filenaming.py
    # and set INSTRUMENT.
    INSTRUMENT: str = "NOAA20"
    RESOLUTION_KM: float = 111.0
    TIME_MATCH: TimeMatch = TimeMatch.DAILY
    GRANULE_DATE_WINDOW: np.timedelta64 | None = np.timedelta64(0, "D")
    VARIABLES: tuple[VariableSpec, ...] = (
        VariableSpec(
            name="Optical_Depth_550",
            dtype="float32",
            # CERES averages aerosol optical depth arithmetically over its footprint:
            # SSF-137 takes "an arithmetic mean ... of all imager pixels in the angular
            # bin before they are weighted by the PSF" (CERES SSF Collection Guide,
            # Release 2, p. 101, https://ceres.larc.nasa.gov/documents/collect_guide/pdf/SSF_CG_R2V1.pdf).
            aggregation="weighted_mean",
            modes=_MODES,
            n_categories=None,
            standard_deviation=True,
        ),
        VariableSpec(
            name="Aerosol_Type",
            dtype="int16",
            # Categorical: the single aggregated (most-common) aerosol type in
            # the footprint. A std-dev companion is (correctly) not generated for
            # weighted_mode variables.
            aggregation="weighted_mode",
            modes=_MODES,
            n_categories=_N_AEROSOL_TYPES,
        ),
    )
    # A footprint spans several aerosol types. ``Aerosol_Type`` above is the single
    # aggregated result; these three report the ranked mix (1st/2nd/3rd most common by
    # PSF-weighted area), computed during PSF aggregation from the same modal field rather
    # than read from a source field -- hence here rather than in VARIABLES, mirroring the
    # IGBP reader's ranked surface types.
    ADDITIONAL_PRODUCT_VARIABLES: tuple[VariableSpec, ...] = (
        VariableSpec(
            name="Aerosol_Type_Primary",
            dtype="int16",
            aggregation="weighted_mode_primary",
            modes=_MODES,
            n_categories=_N_AEROSOL_TYPES,
        ),
        VariableSpec(
            name="Aerosol_Type_Secondary",
            dtype="int16",
            aggregation="weighted_mode_secondary",
            modes=_MODES,
            n_categories=_N_AEROSOL_TYPES,
        ),
        VariableSpec(
            name="Aerosol_Type_Tertiary",
            dtype="int16",
            aggregation="weighted_mode_tertiary",
            modes=_MODES,
            n_categories=_N_AEROSOL_TYPES,
        ),
    )

    @classmethod
    def granule_span(cls, path: Path) -> tuple[np.datetime64, np.datetime64]:
        """Return the day the composite covers, from its ``time_coverage_start`` / ``time_coverage_end`` attributes.

        Parameters
        ----------
        path : Path
            One staged AERDB_D3 granule.

        Returns
        -------
        tuple[np.datetime64, np.datetime64]
            ``(start, end)`` as UTC ``datetime64[ns]``.

        Raises
        ------
        ValueError
            If either attribute is missing or is not an ISO 8601 instant.
        """
        return read_granule_time_coverage(path, source=cls.READER_KEY)

    def _load_native(self) -> GridSamples:
        """Read the full NOAA-20 VIIRS aerosol grid once.

        Opens the NetCDF4 file, reads the root coordinate arrays (ascending
        latitude, no transpose needed) and both the AOD and aerosol-type fields,
        replaces each field's fill and out-of-``valid_range`` values with NaN, and
        stacks the two fields in ``VARIABLES`` order.

        Returns
        -------
        GridSamples
            ``data`` is float32 shape ``(2, n_lat, n_lon)`` with axis 0 =
            [Optical_Depth_550, Aerosol_Type] (fill / out-of-range as NaN). The categorical
            aerosol type is carried as float32 with NaN fill here; its ``int16``
            product dtype is applied at product-write time (the same convention
            IGBP uses).

        Raises
        ------
        ValueError
            If either field lacks a ``_FillValue`` or ``valid_range`` attribute, or the
            aerosol-type ``valid_range`` admits a code outside the 8 categories (0..7).
        """
        with netCDF4.Dataset(str(self.single_file_path), "r") as ds:
            # Root-level coordinate arrays: (180,) and (360,) respectively.
            lats_full = np.array(ds.variables[_LAT_VAR][:], dtype=np.float64)
            lons_full = np.array(ds.variables[_LON_VAR][:], dtype=np.float64)

            # Both fields are stored (Latitude, Longitude) -- no transpose needed.
            aod = self._valid_values(ds.variables[_AOD_VARIABLE])
            type_variable = ds.variables[_AEROSOL_TYPE_VARIABLE]
            aerosol_type = self._valid_values(type_variable)
            type_range = np.asarray(type_variable.valid_range)

        # The modal / ranked-type histograms have one bin per category, so a code the
        # file calls valid must still be one of the 8 types.
        if type_range.min() < 0 or type_range.max() > _N_AEROSOL_TYPES - 1:
            raise ValueError(
                f"{self.single_file_path}: {_AEROSOL_TYPE_VARIABLE} valid_range is {type_range.tolist()}, but this "
                f"reader maps aerosol types 0..{_N_AEROSOL_TYPES - 1}. The product's category set has changed; "
                "update the reader's aerosol-type categories before reading it."
            )

        # Stack in VARIABLES order: axis 0 = [Optical_Depth_550, Aerosol_Type].
        data = np.stack([aod, aerosol_type], axis=0)  # (2, n_lat_full, n_lon_full)
        return GridSamples(lat_axis=lats_full, lon_axis=lons_full, data=data)

    def _valid_values(self, variable: netCDF4.Variable) -> np.ndarray:
        """Return one field as float32 with its own fill and out-of-range values as NaN.

        Raises
        ------
        ValueError
            If the field lacks a ``_FillValue`` or ``valid_range`` attribute.
        """
        missing = [attr for attr in ("_FillValue", "valid_range") if not hasattr(variable, attr)]
        if missing:
            raise ValueError(
                f"{self.single_file_path}: {variable.name} has no {' or '.join(missing)} attribute. The Deep Blue "
                "AERDB_D3_VIIRS_NOAA20 granule carries both on every field; stage the granule as distributed."
            )
        # netCDF4's automatic masking applies the field's own _FillValue and valid_range,
        # compared in the stored dtype before the cast.
        return np.ma.asarray(variable[:]).astype(np.float32).filled(np.nan)
