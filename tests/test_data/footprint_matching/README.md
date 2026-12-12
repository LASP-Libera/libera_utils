# Shortened real granules

Small files cut from real ancillary granules, so the footprint matching reader unit tests
run on the formats as distributed, and from a real Libera CF-CAM granule, so the FMATCH-CAM
cloud fraction read runs on that product's layout. The `fmatch_real_data_path` fixture points here.

The reader granules cover 2026-06-11, the day of the synthetic L1B input the FMATCH runner
tests write, so a run on that input passes the runner's granule date check. Two do not: the
IGBP map is annual and is not dated, and no CLDPIX granule of that day is available, so the
CLDPIX file is a 2020-04-10 granule. The `stage_fmatch_ancillary_granules` fixture gives the
runner tests a copy of it dated onto 2026-06-11: its `time_coverage_start`,
`time_coverage_end`, `Year` and `JDay` attributes move to that day, and every value is
unchanged.

Every value in a file is copied unchanged from its source granule. Only the extent and
the variable list are reduced. Where a reader checks a file's grid metadata against its
arrays, that metadata is rewritten to describe the window. Each file was checked when it
was cut: its reader serves the same samples from it as from the source granule. The
exception is cell-center coordinates recomputed from rewritten sinusoidal corners, which
agree to 1e-9 degrees. The swath granules (CLDPIX, SSF) keep three contiguous blocks at
the start, middle and end of the hour, so a granule still spans the hour; every kept
point is served as from the source, and the sample spacing the reader measures on the
granule differs by under 0.4% (CLDPIX 7.204 km against 7.177 km, SSF 87.558 km against
87.573 km).

The `ceres_ssf` reader reads the SSF granule, a CERES SSF Edition1C granule.

| File                                                             | Reader          | Source granule                                                                         | Kept                                                                                                                                                                                                                                                                                                                                                                                         |
| ---------------------------------------------------------------- | --------------- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `era5_single_levels_20260611T00_subset.nc`                       | `era5_surface`  | ERA5 single levels, CDS NetCDF4 download, 2026-06-11, 24 hourly steps                  | The 00:00 step. Latitude 50N..40N, longitude 250..260 (110W..100W) on the download's 0..359.75 axis, 41 x 41 cells. All variables (`u10`, `v10`, `d2m`, `t2m`, `sp`, `fal`, `z`) and attributes.                                                                                                                                                                                             |
| `era5_pressure_levels_20260611T00_subset.nc`                     | `era5_pressure` | ERA5 pressure levels, CDS NetCDF4 download, 2026-06-11, 24 hourly steps, all 37 levels | The 00:00 step and the same window, 41 x 41 cells, on the download's 0..359.75 axis. All variables (`t`, `z`, `o3`, `q`, `r`) at all 37 levels.                                                                                                                                                                                                                                              |
| `AERDB_D3_VIIRS_NOAA20.A2026162.021.2026166001045_subset.nc`     | `viirs_aod`     | `AERDB_D3_VIIRS_NOAA20.A2026162.021.2026166001045.nc`                                  | The full 180 x 360 grid. `Latitude_1D`, `Longitude_1D`, `Aerosol_Optical_Thickness_550_Land_Ocean_Mean`, `Aerosol_Type_Land_Ocean_Mode`, and the global attributes.                                                                                                                                                                                                                          |
| `MCD12Q1.A2025001.h21v07.061.2026293135651_subset.hdf`           | `igbp`          | `MCD12Q1.A2025001.h21v07.061.2026293135651.hdf`                                        | Rows 1860..1979 and columns 1680..1799 of the tile (near 12N, 38E), 120 x 120 pixels. `LC_Type1` with its attributes and dimension names, plus `HDFEOSVersion` and the DOI attributes. `StructMetadata.0` is rewritten: `XDim`/`YDim`, the sinusoidal corners, and the field list. `CoreMetadata.0` and `ArchiveMetadata.0` are dropped.                                                     |
| `NISE_AMSR2_20260611_subset.HDFEOS`                              | `nise`          | `NISE_AMSR2_20260611.HDFEOS`                                                           | Both full 721 x 721 `Extent` grids, Northern first, with their dimension names. The reader fixes the EASE-Grid geometry, so the grids are not cut. The `Age` fields and `age_grid_key` are dropped, and `StructMetadata.0` no longer lists `Age`.                                                                                                                                            |
| `CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.2020041015_subset.nc`    | `cldpix`        | `CER_CLDPIX_NOAA20-VIIRS_1P9test_000000.2020041015.nc`                                 | Scanlines 0..39, 8040..8079 and 16080..16119 (the start, middle and end of the hour), all 400 pixels. `Latitude`, `Longitude`, `Observation_Time`, nine cloud fields (the five the reader reads among them), and the global attributes, including `time_coverage_start`/`time_coverage_end`.                                                                                                 |
| `CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.2026061100_subset.nc` | `ceres_ssf`     | `CER_SSF_NOAA20-FM6-VIIRS_Edition1C_103103.2026061100.nc`                              | Footprints 0..1499, 51883..53382 and 103766..105265 of 105266 (the start, middle and end of the hour). From `Time_and_Position`: `instrument_fov_latitude`, `instrument_fov_longitude`, `time`, `sample_number`. Every group variable the reader reads, at full size on its other dimensions, and the `Conditions`, `LowerUpper` and `MultiCld` coordinate variables. The global attributes. |
| `EASE2_M36km.LOCImask_land50_coast0km.964x406_subset.bin`        | none            | `EASE2_M36km.LOCImask_land50_coast0km.964x406.bin`                                     | Rows 200..209 of the 964 x 406 uint8 grid, as stored (row-major, 9640 bytes).                                                                                                                                                                                                                                                                                                                |

The land/ocean mask has no reader yet.

The filename tests parse each file's upstream name, which is its name here without
`_subset`.

## Zipped ancillary products

The SDC ingests IGBP and the land/ocean mask only as zips it builds and names. Each zip
here holds one of the shortened files above, byte for byte, under its upstream name (its
name here without `_subset`), so the tests run on the zip as ingested. The
`fmatch_real_ancillary_zips` fixture returns them, and the FMATCH runner tests stage the
IGBP zip as the run's IGBP input.

| Zip                                                  | Holds                                                     |
| ---------------------------------------------------- | --------------------------------------------------------- |
| `MODIS-IGBP_061_2025_R20261020T120000000000.zip`     | `MCD12Q1.A2025001.h21v07.061.2026293135651_subset.hdf`    |
| `NSIDC-LAND-OCEAN-MASK_1_R20261020T120000000000.zip` | `EASE2_M36km.LOCImask_land50_coast0km.964x406_subset.bin` |

Each zip holds its one file at the top level, deflated, dated 2026-10-20 12:00:00 (the
zip's revision time) with mode 0644, so rebuilding it from the loose file gives the same
bytes. A test checks that each zip still holds its loose file unchanged.

## Libera product inputs

| File                                                                             | Read by                      | Source granule                                                                                                                                         | Kept                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| -------------------------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `LIBERA_L2_CF-CAM_V0-1-0_20260712T032817_20260712T032827_R26294210139_subset.nc` | `load_cf_cam_cloud_fraction` | `LIBERA_L2_CF-CAM_V0-1-0_20260712T032817_20260712T032827_R26294210139.nc`, a development-stage CF-CAM granule from the Camera Cloud Fraction algorithm | Rows 3..7, 11..15 and 33..36 of 37 on `RADIOMETER_TIME`: across the first 2.47 s gap between camera-covered runs, across a 20 ms step (one radiometer sample skipped) and the next gap, and the end of the file. Every variable and global attribute, with its dtype, `_FillValue` and contiguous storage. The source's `summary` attribute marks its values as placeholders, not for science use; the file is kept for its layout and encoding. |

The CF-CAM file keeps the source's names: FMATCH reads its `cam_cloud_fraction` (a
fraction, units `1`) and converts it to percent. Its revision field `R26294210139` does
not parse as a Libera filename, so the tests read the file by path and no test selects
it from a manifest.

Sources:

- ERA5: Copernicus Climate Data Store, `reanalysis-era5-single-levels` and
  `reanalysis-era5-pressure-levels`.
- AERDB_D3_VIIRS_NOAA20: NASA LAADS DAAC, Deep Blue Level 3 daily aerosol.
- MCD12Q1: NASA LP DAAC.
- NISE: NSIDC, Near-real-time Ice and Snow Extent (NISE), AMSR-2.
- CERES SSF and CLDPIX: NASA Langley ASDC.
- EASE2_M36km.LOCImask: NSIDC, EASE-Grid 2.0 Land-Ocean-Coastline-Ice Masks (NSIDC-0609).
- CF-CAM: the Libera Camera Cloud Fraction algorithm.
