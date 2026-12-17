"""Unit tests for VIIRSAODReader.

Uses synthetic AERDB_D3_VIIRS_NOAA20 Deep Blue aerosol NetCDF4 fixtures created
by the ``aod_noaa20_file_factory`` fixture.

Real files come from the NASA Deep Blue single-sensor Level-3 daily product, e.g.
``AERDB_D3_VIIRS_NOAA20.A2026001.002.2026005001030.nc``; the reader reads the
root-level ``Aerosol_Optical_Thickness_550_Land_Ocean_Mean`` (AOD) and
``Aerosol_Type_Land_Ocean_Mode`` (aerosol type) fields.
"""

from collections.abc import Callable

import numpy as np
import pytest

from libera_utils.footprint_matching.readers.aod import VIIRSAODReader
from libera_utils.footprint_matching.types import BoundingBox
from tests.unit.test_footprint_matching.test_readers.grid_helpers import region as _region
from tests.unit.test_footprint_matching.test_readers.grid_helpers import sample_at

# The fixture granules cover 2026-01-01; on their 10.5..17.5 E grid the 13:30 overpass falls near 12:20 UTC.
_T = np.datetime64("2026-01-01T00:00:00", "ns")

_N_LAT = 4
_N_LON = 8
_LAT_MIN = 0.5
_LAT_MAX = 3.5
_LON_MIN = 10.5
_LON_MAX = 17.5
_AOD_FILL = 0.2
_AEROSOL_TYPE = 1  # smoke

# Axis-0 indices into the stacked (n_var, n_lat, n_lon) array, in VARIABLES order.
_AOD_AXIS = 0
_TYPE_AXIS = 1


@pytest.fixture
def aod_reader_factory(aod_noaa20_file_factory) -> Callable[..., VIIRSAODReader]:
    """Factory building a ``VIIRSAODReader`` over a file on this module's grid; keywords pass to the file writer."""

    def _make(**kwargs) -> VIIRSAODReader:
        kwargs.setdefault("aod_fill", _AOD_FILL)
        kwargs.setdefault("aerosol_type_value", _AEROSOL_TYPE)
        fixture_path = aod_noaa20_file_factory(
            n_lat=_N_LAT,
            n_lon=_N_LON,
            lat_min=_LAT_MIN,
            lat_max=_LAT_MAX,
            lon_min=_LON_MIN,
            lon_max=_LON_MAX,
            **kwargs,
        )
        return VIIRSAODReader([fixture_path])

    return _make


def _full_bbox() -> BoundingBox:
    return BoundingBox(_LAT_MIN - 0.1, _LAT_MAX + 0.1, _LON_MIN - 0.1, _LON_MAX + 0.1)


class TestVIIRSAODReaderLoadSpatialRegion:
    def test_full_box_serves_both_fields(self, aod_reader_factory):
        """A query enclosing the whole grid serves both fields' values unchanged, as float32, for every cell.

        Aggregation indexes the served values by variable on axis 0, so each cell must come back with one value per
        declared variable; each value is transformed only once, by aggregation, so the reader must not alter in-range
        AOD or change an aerosol-type code, which would assign a footprint to the wrong category. The source key
        attributes the samples to this reader, and a daily aerosol composite carries no timestamp source.

        Builds a 4 x 8 fixture with AOD 0.2 and aerosol type 1 (smoke) in every cell and no fill pixel, queries a box
        enclosing it, and asserts a float32 ``(2, 4, 8)`` grid whose AOD plane is 0.2 and aerosol-type plane is 1, with
        source ``"VIIRS_AOD"`` and no timestamp source.
        """
        reader = aod_reader_factory(include_fill_pixel=False)
        data, _, _ = _region(reader, _full_bbox(), _T)
        assert data.shape == (2, _N_LAT, _N_LON)
        assert data.dtype == np.float32
        assert np.allclose(data[_AOD_AXIS], _AOD_FILL, atol=1e-5)
        assert np.allclose(data[_TYPE_AXIS], _AEROSOL_TYPE, atol=1e-5)
        samples = reader.samples_in(_full_bbox(), _T)
        assert samples.source == "VIIRS_AOD"
        assert samples.timestamp_source is None

    def test_cell_with_both_fields_fill_is_not_served(self, aod_reader_factory):
        """A cell holding the file's -999 ``_FillValue`` in both fields is not served at all.

        A cell with no retrieval that day is not an observation: kept, it could be the sample nearest a footprint in
        time and displace another day's retrieval of the same location, and a fill sentinel left as a number would be
        averaged into the footprint's AOD or counted as an aerosol category.

        Writes the fill value into cell (0, 0) of both fields and asserts the other 31 cells are served, all finite,
        and none at that cell's location.
        """
        reader = aod_reader_factory(include_fill_pixel=True)
        samples = reader.samples_in(_full_bbox(), _T)
        assert samples.n_samples == _N_LAT * _N_LON - 1
        assert np.isfinite(samples.values).all()
        assert not np.any((samples.lats == _LAT_MIN) & (samples.lons == _LON_MIN))

    @pytest.mark.parametrize(
        ("kwargs", "aod", "aerosol_type"),
        [
            pytest.param({"aod_fill": 99.0}, np.nan, _AEROSOL_TYPE, id="aod-above-range"),
            pytest.param({"aod_fill": 7.0}, 7.0, _AEROSOL_TYPE, id="aod-high-in-range"),
            pytest.param(
                {"aod_fill": 3.0, "aod_valid_range": (0.0, 2.0)}, np.nan, _AEROSOL_TYPE, id="aod-outside-file-range"
            ),
            pytest.param({"aerosol_type_value": 99}, _AOD_FILL, np.nan, id="type-out-of-range"),
        ],
    )
    def test_values_outside_the_fields_valid_range_are_nan(self, kwargs, aod, aerosol_type, aod_reader_factory):
        """A value outside its own field's ``valid_range`` is served as NaN, and the other field's value is kept.

        An out-of-range AOD is not a valid retrieval and would skew the footprint mean, and an aerosol-type code with no
        category has no bin in the mode aggregation; masking one field must not discard the valid other field in the
        same cell. Heavy-smoke scenes produce AOD between 5 and 10, so values high but in range must be kept, and the
        file, not a default, is the authority on which values are valid.

        Writes one value to every cell: AOD 99 (outside the file's [0, 10]), AOD 7 (inside it), AOD 3 with the file's
        AOD ``valid_range`` narrowed to [0, 2], or aerosol type 99 (outside [0, 7]); asserts each plane is NaN or the
        value written.
        """
        reader = aod_reader_factory(include_fill_pixel=False, **kwargs)
        data, _, _ = _region(reader, _full_bbox(), _T)
        np.testing.assert_allclose(data[_AOD_AXIS], np.full((_N_LAT, _N_LON), aod), atol=1e-5)
        np.testing.assert_allclose(data[_TYPE_AXIS], np.full((_N_LAT, _N_LON), aerosol_type), atol=1e-5)

    @pytest.mark.parametrize(
        ("fill_values", "masked_axis", "kept_axis"),
        [
            ({"aod_fill_value": _AOD_FILL}, _AOD_AXIS, _TYPE_AXIS),
            ({"aerosol_type_fill_value": _AEROSOL_TYPE}, _TYPE_AXIS, _AOD_AXIS),
        ],
    )
    def test_fill_value_comes_from_each_field(self, fill_values, masked_axis, kept_axis, aod_reader_factory):
        """Each field is masked with its own ``_FillValue`` attribute, independently of the other field's.

        The two fields declare their sentinels separately, so applying one field's fill to the other would keep fill
        values in one or discard valid data in the other.

        Parametrized over which field gets a ``_FillValue`` equal to the constant the fixture writes in every cell (AOD
        0.2 or aerosol type 1); asserts that field's plane is all NaN and the other field's plane is all finite.
        """
        # A field whose own _FillValue equals the fixture's constant is masked; the other field is not.
        reader = aod_reader_factory(include_fill_pixel=False, **fill_values)
        data, _, _ = _region(reader, _full_bbox(), _T)
        assert np.all(np.isnan(data[masked_axis]))
        assert np.all(np.isfinite(data[kept_axis]))

    @pytest.mark.parametrize(
        ("field", "match"),
        [
            ("aod_fill_value", "has no _FillValue attribute"),
            ("aerosol_type_fill_value", "has no _FillValue attribute"),
            ("aod_valid_range", "has no valid_range attribute"),
            ("aerosol_type_valid_range", "has no valid_range attribute"),
        ],
    )
    def test_field_without_fill_or_range_attribute_raises(self, field, match, aod_reader_factory):
        """``VIIRSAODReader`` raises ``ValueError`` when either field lacks its ``_FillValue`` or ``valid_range``.

        Without ``_FillValue`` the reader cannot tell fill from data, and it masks out-of-range values only by the
        file's own ``valid_range``; serving sentinels or invalid values as data would silently corrupt the product, so
        the read stops instead.

        Parametrized over the two attributes of each field; writes the fixture without that attribute and asserts
        ``samples_in`` raises with a message naming the missing attribute.
        """
        reader = aod_reader_factory(include_fill_pixel=False, **{field: None})
        with pytest.raises(ValueError, match=match):
            reader.samples_in(_full_bbox(), _T)

    def test_aerosol_type_range_beyond_the_categories_raises(self, aod_reader_factory):
        """``VIIRSAODReader`` raises ``ValueError`` when the aerosol-type ``valid_range`` admits codes outside 0..7.

        The modal and ranked aerosol-type aggregations have one bin per known category, so a file whose valid range
        admits more codes means the product's category set has changed and the reader must be updated before reading it.

        Writes an aerosol-type ``valid_range`` of [0, 9] and asserts ``samples_in`` raises with a message quoting that
        range and the 0..7 the reader maps.
        """
        reader = aod_reader_factory(aerosol_type_valid_range=(0, 9))
        with pytest.raises(ValueError, match=r"valid_range is \[0, 9\].*aerosol types 0..7"):
            reader.samples_in(_full_bbox(), _T)


class TestVIIRSAODReaderRealSubset:
    """The full 1 degree grid of a real AERDB_D3_VIIRS_NOAA20 granule (2026-06-11).

    Only the coordinates and the two fields the reader reads are kept. Pinned values
    are the source granule's own.
    """

    @pytest.fixture
    def reader(self, fmatch_real_data_path):
        return VIIRSAODReader([fmatch_real_data_path / "AERDB_D3_VIIRS_NOAA20.A2026162.021.2026166001045_subset.nc"])

    def test_points_are_one_degree_cell_centers_timed_at_the_overpass(self, reader):
        """On a real granule, ``VIIRSAODReader`` loads each retrieved cell at its 1 degree cell center, timed on its day.

        Each cell is served at its own coordinate and time, so a shifted or truncated axis would place every AOD and
        aerosol type at the wrong location, and a time outside the granule's day would match footprints a day away.

        Loads the real granule subset and asserts every point lies on a cell center between -89.5 and 89.5 north and
        -179.5 and 179.5 east, and every time falls on 2026-06-11, the granule's day.
        """
        points = reader._load_granule(reader.file_paths[0])
        assert np.allclose(np.mod(points.lats, 1.0), 0.5)
        assert np.allclose(np.mod(points.lons, 1.0), 0.5)
        assert points.lats.min() >= -89.5
        assert points.lats.max() <= 89.5
        assert points.lons.min() >= -179.5
        assert points.lons.max() <= 179.5
        assert (points.times.astype("datetime64[D]") == np.datetime64("2026-06-11")).all()

    def test_fill_and_out_of_range_cells_are_nan(self, reader):
        """On a real granule, no fill value is loaded as a number and every loaded value lies in its valid range.

        This checks the masking against the provider's own attributes rather than the synthetic fixture's: an unmasked
        -999 fill would show up as a negative AOD or an unknown aerosol code.

        Loads the granule and asserts exactly 25191 cells hold a finite AOD (the source granule's count inside the
        valid range), no AOD is below 0, and the aerosol-type codes are all 0 to 7.
        """
        points = reader._load_granule(reader.file_paths[0])
        aod, aerosol_type = points.values[_AOD_AXIS], points.values[_TYPE_AXIS]
        # 25 191 of the 64 800 cells hold an AOD inside valid_range 0..10; the rest are -999 fill.
        assert np.isfinite(aod).sum() == 25191
        assert np.nanmin(aod) >= 0.0
        assert set(np.unique(aerosol_type[np.isfinite(aerosol_type)])) <= set(range(8))

    def test_values_at_a_cell_are_the_granules(self, reader):
        """On a real granule, the sample served at one cell carries that cell's AOD and aerosol type from the file.

        This checks the whole read path, from the file's arrays through the box query to one served sample, against
        values pinned from the source granule, so a misaligned axis or swapped field would serve another cell's values.

        Queries a 1 degree box around 15.5 S, 21.5 E and asserts the sample there has AOD 0.05647 and aerosol type 6.
        """
        samples = reader.samples_in(BoundingBox(-16.0, -15.0, 21.0, 22.0), np.datetime64("2026-06-11T12:00", "ns"))
        aod, aerosol_type = sample_at(samples, -15.5, 21.5)
        assert aod == pytest.approx(0.05647, abs=1e-5)
        assert aerosol_type == 6

    def test_granule_span_is_the_granule_date(self, fmatch_real_ancillary_granules):
        """``VIIRSAODReader.granule_span`` dates the real granule from its ``time_coverage_start`` / ``time_coverage_end`` attributes: the day ``A2026162`` in its name.

        The FMATCH runner rejects a granule whose span lies more than a day from the input's footprint times, so a
        misread span would reject the right granule or accept one from the wrong day. Read without constructing the
        reader, as the runner reads it.
        """
        start, end = VIIRSAODReader.granule_span(fmatch_real_ancillary_granules["VIIRS_AOD"])
        assert start == np.datetime64("2026-06-11T00:00:00", "ns")
        assert end == np.datetime64("2026-06-11T23:59:59", "ns")


class TestVIIRSAODGranuleSpan:
    """``VIIRSAODReader.granule_span`` dates a granule from its ``time_coverage_start`` / ``time_coverage_end`` attributes."""

    def test_granule_without_a_date_raises(self, aod_noaa20_file_factory):
        """``VIIRSAODReader.granule_span`` raises ``ValueError`` for a granule that does not record the day it covers.

        A run compares each granule's day with the footprint times to refuse a file from the wrong day, and the reader
        times every cell from that day. A file with no date cannot be checked or timed, and guessing its day could
        match footprints to aerosol from another day, so the read stops and names the missing attribute.

        Writes a synthetic granule without the ``time_coverage_start`` and ``time_coverage_end`` attributes and asserts
        the error names ``time_coverage_start``.
        """
        path = aod_noaa20_file_factory(day=None)

        with pytest.raises(ValueError, match="time_coverage_start"):
            VIIRSAODReader.granule_span(path)


class TestVIIRSAODReaderNearestDay:
    """Each footprint takes the cells nearest it in time across the D-1, D and D+1 granules."""

    # The granules of D-1, D and D+1, each with its own constant AOD so the day served can be read off the value.
    _DAYS = {"2026-01-01": 0.1, "2026-01-02": 0.2, "2026-01-03": 0.3}
    _D = np.datetime64("2026-01-02", "ns")

    @pytest.fixture
    def three_days(self, aod_noaa20_file_factory):
        """Factory writing one granule per day on a given longitude grid; ``fill_days`` are written as all fill."""

        def _write(lon_min, lon_max, n_lon, days=None, fill_days=()):
            return [
                aod_noaa20_file_factory(
                    n_lat=1,
                    n_lon=n_lon,
                    lat_min=10.5,
                    lat_max=10.5,
                    lon_min=lon_min,
                    lon_max=lon_max,
                    aod_fill=aod,
                    include_fill_pixel=day in fill_days,
                    write_histogram=False,
                    day=day,
                    filename=f"aerdb_{day}.nc",
                )
                for day, aod in self._DAYS.items()
                if days is None or day in days
            ]

        return _write

    @staticmethod
    def _aod_values(paths, bbox, time):
        samples = VIIRSAODReader(paths).samples_in(bbox, time)
        return samples.lons, samples.values[_AOD_AXIS]

    def test_a_late_footprint_takes_the_next_days_overpass(self, three_days):
        """A footprint at 23:00 on D takes D+1's cell where D+1's overpass of its location is the nearer.

        At 172.5 E the 13:30 local-solar-time overpass falls at 02:00 UTC every day, so for a footprint at 23:00 on D
        D+1's cell is 3 h away and D's 21 h; serving D's would pair the footprint with aerosol observed most of a day
        earlier when an observation three hours later exists.

        Writes D-1, D and D+1 granules at 172.5 E with AOD 0.1, 0.2 and 0.3, queries at D 23:00, and asserts only
        D+1's 0.3 is served.
        """
        paths = three_days(172.5, 172.5, 1)
        _, aod = self._aod_values(paths, BoundingBox(10.0, 11.0, 172.0, 173.0), self._D + np.timedelta64(23, "h"))
        np.testing.assert_allclose(aod, [0.3])

    def test_a_footprint_near_its_days_overpass_takes_its_own_day(self, three_days):
        """A footprint at 12:00 on D takes D's cell where D's overpass is an hour away.

        At 7.5 E the overpass falls at 13:00 UTC, so D's cell is the nearest in time and the neighbouring days', 23 and
        25 h away, are not served.

        Writes the three granules at 7.5 E, queries at D 12:00 and asserts only D's 0.2 is served.
        """
        paths = three_days(7.5, 7.5, 1)
        _, aod = self._aod_values(paths, BoundingBox(10.0, 11.0, 7.0, 8.0), self._D + np.timedelta64(12, "h"))
        np.testing.assert_allclose(aod, [0.2])

    def test_a_box_across_the_overpass_midnight_takes_one_overpass(self, three_days):
        """A box straddling 157.5 W, where the overpass falls at 00:00 UTC, takes D's east cell and D+1's west cell.

        East of 157.5 W the overpass falls late in the UTC day and west of it early, so at D 23:59 the one overpass
        nearest the footprint is D's 156.5 W cell (23:56) and D+1's 158.5 W cell (00:04): the cells of that overpass are
        served together, and D's own 158.5 W cell, 24 h earlier, is not.

        Writes the three granules at 158.5 W and 156.5 W, queries a box spanning both at D 23:59, and asserts 156.5 W
        carries D's 0.2 and 158.5 W carries D+1's 0.3.
        """
        paths = three_days(-158.5, -156.5, 2)
        bbox = BoundingBox(10.0, 11.0, -159.0, -156.0)
        lons, aod = self._aod_values(paths, bbox, self._D + np.timedelta64(23 * 60 + 59, "m"))
        assert dict(zip(lons.tolist(), aod.tolist(), strict=True)) == pytest.approx({-156.5: 0.2, -158.5: 0.3})

    def test_a_cell_with_no_retrieval_does_not_displace_another_days(self, three_days):
        """When D+1's nearer cell holds no retrieval, a footprint at 23:00 on D takes D's retrieval.

        A cell that is fill in every field was not observed that day (cloud, glint, night), so it is not the nearest
        observation; serving it would leave the footprint with no aerosol value though D holds one.

        Writes the three granules at 172.5 E with D+1's cell all fill, queries at D 23:00 and asserts D's 0.2 is served.
        """
        paths = three_days(172.5, 172.5, 1, fill_days=("2026-01-03",))
        _, aod = self._aod_values(paths, BoundingBox(10.0, 11.0, 172.0, 173.0), self._D + np.timedelta64(23, "h"))
        np.testing.assert_allclose(aod, [0.2])

    def test_nothing_beyond_36_hours_is_served(self, three_days):
        """A footprint more than 36 h from every staged cell of its location gets no samples.

        With only D-1 staged, a footprint at 23:00 on D is 45 h from D-1's 02:00 cell at 172.5 E: too far for that cell
        to describe the aerosol the footprint saw, so the footprint is scored as having no match.

        Writes only D-1's granule at 172.5 E, queries at D 23:00 and asserts zero samples.
        """
        paths = three_days(172.5, 172.5, 1, days=("2026-01-01",))
        lons, _ = self._aod_values(paths, BoundingBox(10.0, 11.0, 172.0, 173.0), self._D + np.timedelta64(23, "h"))
        assert lons.size == 0

    def test_a_polar_box_keeps_only_the_nearest_overpass(self, aod_noaa20_file_factory):
        """A box enclosing a pole spans every longitude, so it serves only the cells of the overpass nearest in time.

        Around a pole the cells' overpass times run across the whole UTC day; the 6 h pass window keeps the cells of the
        one overpass nearest the footprint together and leaves out those observed most of a day apart.

        Writes one granule with eight cells around 89.5 N, 45 degrees apart (overpasses 3 h apart), queries a box
        enclosing the pole at 12:00, and asserts some but not all cells are served, all within 12 h of each other.
        """
        path = aod_noaa20_file_factory(
            n_lat=1, n_lon=8, lat_min=89.5, lat_max=89.5, lon_min=-157.5, lon_max=157.5, include_fill_pixel=False
        )
        samples = VIIRSAODReader([path]).samples_in(
            BoundingBox(89.0, 90.0, -180.0, 180.0), _T + np.timedelta64(12, "h")
        )
        assert 0 < samples.n_samples < 8
        assert samples.times.max() - samples.times.min() <= np.timedelta64(12, "h")
