# Filename test samples

Real files the filename tests parse by their upstream names. No reader reads them.

| File                                                      | Source file                                        | Kept                                                                          |
| --------------------------------------------------------- | -------------------------------------------------- | ----------------------------------------------------------------------------- |
| `EASE2_M36km.LOCImask_land50_coast0km.964x406_subset.bin` | `EASE2_M36km.LOCImask_land50_coast0km.964x406.bin` | Rows 200..209 of the 964 x 406 uint8 grid, as stored (row-major, 9640 bytes). |

The filename tests parse the file's upstream name, which is its name here without
`_subset`.

## Land/ocean mask zip

The land/ocean mask is ingested only as a zip the SDC names. The zip here holds the
shortened grid above, byte for byte, under its upstream name, so the tests run on the zip
as ingested.

| Zip                                                  | Holds                                                     |
| ---------------------------------------------------- | --------------------------------------------------------- |
| `NSIDC-LAND-OCEAN-MASK_1_R20261020T120000000000.zip` | `EASE2_M36km.LOCImask_land50_coast0km.964x406_subset.bin` |

The zip holds its one file at the top level, deflated, dated 2026-10-20 12:00:00 (the
zip's revision time) with mode 0644, so rebuilding it from the loose file gives the same
bytes. A test checks that the zip still holds its loose file unchanged.

Source:

- EASE2_M36km.LOCImask: NSIDC, EASE-Grid 2.0 Land-Ocean-Coastline-Ice Masks (NSIDC-0609).
