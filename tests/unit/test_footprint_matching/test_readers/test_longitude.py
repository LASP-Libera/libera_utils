"""Unit tests for the readers' longitude-convention helper.

These cover :mod:`libera_utils.footprint_matching.readers._longitude`: longitude
normalization and the UTC instant of a local solar time.
"""

import numpy as np
import pytest

from libera_utils.footprint_matching.readers._longitude import normalize_longitude, utc_of_local_solar_time


@pytest.mark.parametrize(
    ("lon", "expected"),
    [
        pytest.param(
            [0.0, 90.0, 180.0, 270.0, 350.0, 359.9],
            [0.0, 90.0, -180.0, -90.0, -10.0, -0.1],
            id="0..360",
        ),
        pytest.param(
            [-179.0, -10.0, 0.0, 45.0, 179.0],
            [-179.0, -10.0, 0.0, 45.0, 179.0],
            id="already-signed",
        ),
    ],
)
def test_normalize_longitude(lon, expected):
    """``normalize_longitude`` maps longitudes onto [-180, 180) and leaves signed ones unchanged.

    ERA5 grids arrive on 0..360 while the readers work in -180..180, so a longitude above 180 left unconverted would
    never match a footprint box in the western hemisphere. A caller can apply the helper without first checking a
    grid's convention only if it is a no-op on longitudes already in range.

    Converts each set of longitudes and asserts each lands on its signed equivalent: on 0..360, 180 maps to -180 and
    359.9 to -0.1; already-signed longitudes come back unchanged.
    """
    assert np.allclose(normalize_longitude(np.array(lon)), expected, atol=1e-6)


DAY = np.datetime64("2026-06-11", "D")


@pytest.mark.parametrize(
    ("lon", "expected"),
    [
        pytest.param(0.0, "2026-06-11T13:30", id="greenwich"),
        pytest.param(90.0, "2026-06-11T07:30", id="90E"),
        pytest.param(-170.0, "2026-06-11T00:50", id="170W-wraps-into-the-day"),
        pytest.param(190.0, "2026-06-11T00:50", id="0..360-convention"),
        pytest.param(-157.5, "2026-06-11T00:00", id="157.5W-midnight"),
    ],
)
def test_utc_of_local_solar_time(lon, expected):
    """``utc_of_local_solar_time`` gives the UTC instant, within the given UTC day, at which a longitude reaches 13:30.

    Local solar time is the time by the sun at a longitude: it runs one hour ahead of UTC for every 15 degrees east. A
    sun-synchronous satellite passes over every longitude at the same local solar time, so this is how the readers
    time the cells of a daily grid that records no observation time (VIIRS AOD, NISE). A wrong instant, or one that
    fell on the day before, would match a footprint to the wrong day's observation.

    Asks for the 13:30 crossing on 2026-06-11 at one longitude per case: 13:30 UTC at Greenwich, 07:30 at 90 E, 00:50
    at 170 W (24:50, wrapped back into the day) and the same at 190 in the 0..360 convention, and 00:00 at 157.5 W,
    where the crossing falls exactly at midnight. Each result must be a ``datetime64[ns]`` equal to the expected
    instant.
    """
    result = utc_of_local_solar_time(np.array([lon]), DAY, 13.5)

    assert result.dtype == np.dtype("datetime64[ns]")
    assert result[0] == np.datetime64(expected, "ns")


def test_utc_of_local_solar_time_keeps_shape_and_gives_nat_for_nan():
    """``utc_of_local_solar_time`` returns one instant per longitude in the input's shape, and NaT for a NaN longitude.

    The readers pass whole arrays of cell longitudes, and each returned time must stay with its own cell. A grid pixel
    that has no place on the Earth has a NaN longitude; it must get NaT ("not a time") and not a made-up instant that
    could be matched to a footprint.

    Passes a 2 x 2 array holding one NaN and asserts the result is 2 x 2, is NaT where the NaN was, and is 02:00 UTC
    for 172.5 E.
    """
    result = utc_of_local_solar_time(np.array([[0.0, np.nan], [90.0, 172.5]]), DAY, 13.5)

    assert result.shape == (2, 2)
    assert np.isnat(result[0, 1])
    assert result[1, 1] == np.datetime64("2026-06-11T02:00", "ns")


@pytest.mark.parametrize("hours", [-0.5, 24.0])
def test_utc_of_local_solar_time_rejects_hours_outside_the_day(hours):
    """``utc_of_local_solar_time`` raises ``ValueError`` for a local solar time outside 0 to under 24 hours.

    A crossing time outside one day is a mistake in the calling reader, such as minutes given as hours. Wrapped
    silently into the day, it would time every cell of a grid at the wrong instant and no one would be told.

    Calls the helper with -0.5 and with 24.0 hours and asserts each raises with a message naming ``local_solar_hours``.
    """
    with pytest.raises(ValueError, match="local_solar_hours"):
        utc_of_local_solar_time(np.array([0.0]), DAY, hours)


def test_utc_of_local_solar_time_rejects_nat_day():
    """``utc_of_local_solar_time`` raises ``ValueError`` when the day is NaT.

    The day comes from a granule's metadata, and NaT ("not a time") means its date was not read. No real crossing time
    can be computed from it, so the helper stops and says so, where a silent result would leave the granule's cells
    with times that match no footprint.

    Calls the helper with ``np.datetime64("NaT")`` as the day and asserts the error message mentions NaT.
    """
    with pytest.raises(ValueError, match="NaT"):
        utc_of_local_solar_time(np.array([0.0]), np.datetime64("NaT"), 13.5)
