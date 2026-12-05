# Demuxed IOV ground-test CCSDS fixture

A single-APID CCSDS file in the demuxed ground naming convention,
`LIBERA_SDC_<apid>_ccsds_<yyyy>_<doy>_<hh>_<mm>_<ss>`. No record header precedes the CCSDS primary
header, so parse it with `skip_header_bytes=0`.

Derived from `../libera_iov_packets/ccsds_2025_346_13_29_47` by stripping the 8-byte record header
from each packet and keeping APID 1057. The time field in the basename is 12:00, the start of the
two-hour bin the 13:29:47 source capture falls in, as `LiberaGroundCcsdsFilename` requires.

| File                                      | APID               | Packets | Exercises                                                                 |
| ----------------------------------------- | ------------------ | ------- | ------------------------------------------------------------------------- |
| `LIBERA_SDC_1057_ccsds_2025_346_12_00_00` | 1057 `icie_nom_hk` | 241     | one RAD ObsID 257 run (`NOM-HK-SWC-405NM-TRIMMED`), its first 188 packets |

Its packet times run from 2025-12-12T13:29:46 to 13:33:47 UTC.
