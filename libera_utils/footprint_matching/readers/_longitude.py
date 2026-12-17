"""Longitude helpers for the readers.

- :func:`normalize_longitude` -- convert a 0..360 longitude convention to -180..180
  (the ERA5 readers' grids arrive on 0..360).
- :func:`utc_of_local_solar_time` -- the UTC instant, within one UTC day, at which a
  longitude reaches a given local solar time (a sun-synchronous satellite's overpass).
"""

import numpy as np


def normalize_longitude(lon: np.ndarray) -> np.ndarray:
    """Convert longitudes from the 0..360 convention to -180..180.

    ERA5 grids store longitude in degrees-east on a 0..360 scale, whereas the
    footprint-matching readers use -180..180. The transform
    ``((lon + 180) % 360) - 180`` maps both conventions onto -180..180 and is a
    no-op for values already in that range.

    Parameters
    ----------
    lon : np.ndarray
        Longitude values in degrees (any convention).

    Returns
    -------
    np.ndarray
        Longitudes wrapped to the half-open interval [-180, 180).
    """
    return ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0


# Degrees of longitude per hour of local solar time: the Earth turns 360 degrees in 24 hours.
_DEGREES_PER_HOUR: float = 15.0

_NANOSECONDS_PER_HOUR: int = 3_600_000_000_000


def utc_of_local_solar_time(lons: np.ndarray, day: np.datetime64, local_solar_hours: float) -> np.ndarray:
    """Return, for each longitude, the UTC instant within ``day`` at which it reaches a local solar time.

    A sun-synchronous satellite crosses every longitude at the same local solar time, so its overpass of a
    location at longitude ``lon`` (degrees east) on UTC day ``day`` falls at
    ``day 00:00 + ((local_solar_hours - lon / 15) mod 24)`` hours UTC. The modulo keeps the instant inside the UTC
    day: a longitude whose local solar time is reached just before 00:00 UTC is given that day's late instant, not
    the previous day's.

    Local solar time here is mean solar time, 15 degrees of longitude per hour. The equation of time, up to about
    16 minutes, is not applied.

    Parameters
    ----------
    lons : np.ndarray
        Longitudes in degrees east, any convention (-180..180 or 0..360). A non-finite longitude gives NaT.
    day : np.datetime64
        The UTC day, at any resolution; only its date is used.
    local_solar_hours : float
        The local solar time in hours after local midnight, 0 to under 24 (13.5 for a 13:30 crossing).

    Returns
    -------
    np.ndarray
        ``datetime64[ns]`` UTC instants, the shape of ``lons``.

    Raises
    ------
    ValueError
        If ``local_solar_hours`` is outside [0, 24), or ``day`` is NaT.
    """
    if not 0.0 <= local_solar_hours < 24.0:
        raise ValueError(
            f"local_solar_hours must be in [0, 24), got {local_solar_hours}. Pass the hour after local midnight at "
            "which the satellite crosses, such as 13.5 for 13:30."
        )
    day_start = np.datetime64(day, "D")
    if np.isnat(day_start):
        raise ValueError("day is NaT. Pass the UTC day the observations belong to.")
    lon = np.asarray(lons, dtype=np.float64)
    hours = np.mod(local_solar_hours - lon / _DEGREES_PER_HOUR, 24.0)
    offsets = np.round(hours * _NANOSECONDS_PER_HOUR)
    times = day_start.astype("datetime64[ns]") + np.where(np.isfinite(offsets), offsets, 0).astype("timedelta64[ns]")
    return np.where(np.isfinite(lon), times, np.datetime64("NaT", "ns"))
