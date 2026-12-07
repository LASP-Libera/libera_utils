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
    """A 13:30 local-solar-time crossing falls at ``13:30 - lon / 15 h`` UTC, wrapped into the UTC day."""
    result = utc_of_local_solar_time(np.array([lon]), DAY, 13.5)

    assert result.dtype == np.dtype("datetime64[ns]")
    assert result[0] == np.datetime64(expected, "ns")


def test_utc_of_local_solar_time_keeps_shape_and_gives_nat_for_nan():
    """An array of longitudes gives an array of instants of the same shape; a NaN longitude gives NaT."""
    result = utc_of_local_solar_time(np.array([[0.0, np.nan], [90.0, 172.5]]), DAY, 13.5)

    assert result.shape == (2, 2)
    assert np.isnat(result[0, 1])
    assert result[1, 1] == np.datetime64("2026-06-11T02:00", "ns")


@pytest.mark.parametrize("hours", [-0.5, 24.0])
def test_utc_of_local_solar_time_rejects_hours_outside_the_day(hours):
    """A local solar time outside [0, 24) raises ``ValueError``."""
    with pytest.raises(ValueError, match="local_solar_hours"):
        utc_of_local_solar_time(np.array([0.0]), DAY, hours)


def test_utc_of_local_solar_time_rejects_nat_day():
    """A NaT day raises ``ValueError``."""
    with pytest.raises(ValueError, match="NaT"):
        utc_of_local_solar_time(np.array([0.0]), np.datetime64("NaT"), 13.5)
