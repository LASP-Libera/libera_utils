"""Unit tests for the reader base classes: the box query, the point index, time selection.

Tests confirm:
- the point index returns exactly the points a brute-force box mask returns
- a grid is sliced inclusively on both edges and flattened row-major
- antimeridian and polar boxes are served whole
- ``DAILY`` ignores time, ``NEAREST_PASS`` keeps one pass, ``NEAREST_STEP`` serves one step
- the registration hook rejects a reader whose time attributes do not match its policy
- the registration hook rejects a ``PRODUCT_STACKS`` declaration the product could not be built from
- a reader missing any one abstract method cannot be instantiated, and is never registered
"""

import numpy as np
import pytest

import libera_utils.footprint_matching.readers  # noqa: F401  (registers the built-in readers)
from libera_utils.constants import DataProductIdentifier
from libera_utils.footprint_matching.readers.base import (
    AncillaryReader,
    PassReader,
    StaticReader,
    SteppedGridReader,
    _PointIndex,
    in_box,
    split_dateline,
)
from libera_utils.footprint_matching.readers.registry import FMATCH_MODE_READERS, ReaderRegistry
from libera_utils.footprint_matching.types import (
    BoundingBox,
    GridSamples,
    OperationalMode,
    PointSamples,
    ProductStack,
    SampleSet,
    TimeMatch,
    VariableSpec,
)
from tests.plugins.footprint_matching_fixtures import UNREAD_GRANULE

_T0 = np.datetime64("2026-01-01T12:00:00", "ns")
_SPEC = VariableSpec(name="v", dtype="float32", aggregation="weighted_mean", modes=frozenset({OperationalMode.CAM}))

# ---------------------------------------------------------------------------
# Minimal concrete readers used only in tests
# ---------------------------------------------------------------------------


class _GridReader(StaticReader):
    """A daily 1 degree global grid whose value is 100 * lat_index + lon_index."""

    READER_KEY = "_base_test_grid"

    PRODUCT_ID = DataProductIdentifier.anc_era5_single_level
    INSTRUMENT = "FAKE"
    GRANULE_DATE_WINDOW = None
    RESOLUTION_KM = 111.0
    TIME_MATCH = TimeMatch.DAILY
    VARIABLES = (_SPEC,)

    def _load_native(self) -> GridSamples:
        lats = np.arange(-89.5, 90.0, 1.0)
        lons = np.arange(-179.5, 180.0, 1.0)
        data = (np.arange(lats.size)[:, None] * 1000 + np.arange(lons.size)[None, :]).astype(np.float32)
        return GridSamples(lat_axis=lats, lon_axis=lons, data=data[np.newaxis])


class _HeldReader(StaticReader):
    """A daily reader whose native data, handed in at construction, is served as returned."""

    READER_KEY = "_base_test_held"

    PRODUCT_ID = DataProductIdentifier.anc_era5_single_level
    INSTRUMENT = "FAKE"
    GRANULE_DATE_WINDOW = None
    RESOLUTION_KM = 1.0
    TIME_MATCH = TimeMatch.DAILY
    VARIABLES = (_SPEC,)

    def __init__(self, native: object) -> None:
        super().__init__([UNREAD_GRANULE])
        self._held = native

    def _load_native(self):
        return self._held


class _HeldPassReader(StaticReader):
    """A nearest-pass reader whose native data, handed in at construction, is served as returned."""

    READER_KEY = "_base_test_held_pass"

    PRODUCT_ID = DataProductIdentifier.anc_era5_single_level
    INSTRUMENT = "FAKE"
    GRANULE_DATE_WINDOW = None
    RESOLUTION_KM = 1.0
    TIME_MATCH = TimeMatch.NEAREST_PASS
    PASS_WINDOW = np.timedelta64(15, "m")
    MAX_TIME_OFFSET = np.timedelta64(3, "h")
    VARIABLES = (_SPEC,)

    def __init__(self, native: object) -> None:
        super().__init__([UNREAD_GRANULE])
        self._held = native

    def _load_native(self):
        return self._held


class _GranuleReader(PassReader):
    """Hourly granules handed in as ``{path: (start, end, PointSamples)}``; counts loads."""

    READER_KEY = "_base_test_granules"

    PRODUCT_ID = DataProductIdentifier.anc_era5_single_level
    INSTRUMENT = "FAKE"
    RESOLUTION_KM = 1.0
    PASS_WINDOW = np.timedelta64(15, "m")
    MAX_TIME_OFFSET = np.timedelta64(3, "h")
    VARIABLES = (_SPEC,)

    def __init__(self, granules: dict) -> None:
        super().__init__(list(granules))
        self._granules = granules
        self.loads: list = []

    # An instance method, since the spans are handed in at construction; a real reader reads them
    # from the granule as a classmethod.
    def granule_span(self, path):
        start, end, _ = self._granules[path]
        return start, end

    def _load_granule(self, path):
        self.loads.append(path)
        return self._granules[path][2]


class _StepReader(SteppedGridReader):
    """Hourly steps whose grid value is the step index; counts loads."""

    READER_KEY = "_base_test_steps"

    PRODUCT_ID = DataProductIdentifier.anc_era5_single_level
    INSTRUMENT = "FAKE"
    GRANULE_DATE_WINDOW = None
    RESOLUTION_KM = 25.0
    MAX_TIME_OFFSET = np.timedelta64(1, "h")
    VARIABLES = (_SPEC,)

    def __init__(self, planes: int = 1, times: np.ndarray | None = None) -> None:
        super().__init__([UNREAD_GRANULE])
        self.loads: list[int] = []
        self._planes = planes
        self._times = _T0 + np.arange(4) * np.timedelta64(1, "h") if times is None else times

    def _step_times(self) -> np.ndarray:
        return self._times

    def _load_step(self, index: int) -> GridSamples:
        self.loads.append(index)
        axis = np.array([0.0, 1.0])
        data = np.full((self._planes, 2, 2), float(index), dtype=np.float32)
        return GridSamples(lat_axis=axis, lon_axis=axis, data=data)


class _BoxHolder:
    """A box-queried native: samples on a 0.5 degree lattice, generated per query."""

    def __init__(self, n_variables: int = 1) -> None:
        self.n_variables = n_variables
        self.queries: list[BoundingBox] = []

    def query_box(self, bbox: BoundingBox):
        self.queries.append(bbox)
        lat_axis = np.arange(-89.75, 90.0, 0.5)
        lon_axis = np.arange(-179.75, 180.0, 0.5)
        lats = lat_axis[(lat_axis >= bbox.lat_min) & (lat_axis <= bbox.lat_max)]
        lons = lon_axis[(lon_axis >= bbox.lon_min) & (lon_axis <= bbox.lon_max)]
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        values = np.tile(lon_grid.ravel().astype(np.float32), (self.n_variables, 1))
        return lat_grid.ravel(), lon_grid.ravel(), values, None


def _random_points(rng: np.random.Generator, n: int, with_times: bool = False) -> PointSamples:
    lats = rng.uniform(-90.0, 90.0, n)
    lons = rng.uniform(-180.0, 180.0, n)
    values = np.arange(n, dtype=np.float32)[np.newaxis, :]
    times = None
    if with_times:
        times = _T0 + rng.integers(0, 24 * 3600, n).astype("timedelta64[s]")
    return PointSamples(lats=lats, lons=lons, values=values, times=times)


def _brute_force(points: PointSamples, bbox: BoundingBox) -> set[float]:
    inside = (
        (points.lats >= bbox.lat_min)
        & (points.lats <= bbox.lat_max)
        & (points.lons >= bbox.lon_min)
        & (points.lons <= bbox.lon_max)
    )
    return set(points.values[0, inside].tolist())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPointIndex:
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_query_matches_brute_force_mask(self, seed):
        """``_PointIndex.query`` returns exactly the points a brute-force box mask over the whole cloud selects.

        The index only looks inside the 1 degree bins a box overlaps; if its bin bookkeeping skipped or
        double-counted a bin, footprints would silently gain or lose samples and their aggregated values
        would be wrong.

        For each seed, 20,000 random points are indexed and 25 random boxes up to 3 degrees across are
        queried; the set of values returned must equal the set a direct mask on the unsorted points gives.
        """
        rng = np.random.default_rng(seed)
        points = _random_points(rng, 20_000)
        index = _PointIndex(points)
        for _ in range(25):
            lat0 = rng.uniform(-88.0, 85.0)
            lon0 = rng.uniform(-178.0, 175.0)
            bbox = BoundingBox(lat0, lat0 + rng.uniform(0.1, 3.0), lon0, lon0 + rng.uniform(0.1, 3.0))
            got = set(index.values[0, index.query(bbox)].tolist())
            assert got == _brute_force(points, bbox)

    def test_box_on_bin_edges_is_inclusive(self):
        """``_PointIndex.query`` includes points lying exactly on the box's edges, even where they sit on a bin edge.

        The box test is inclusive on all four edges; a point on the upper edge falls in the next 1 degree bin, so
        a query that read only the bins strictly inside the box would drop it.

        Two points are placed on opposite corners of a box whose edges are whole degrees, and both must come back
        from the query.
        """
        points = PointSamples(lats=np.array([10.0, 11.0]), lons=np.array([20.0, 21.0]), values=np.array([[1.0, 2.0]]))
        index = _PointIndex(points)
        assert set(index.values[0, index.query(BoundingBox(10.0, 11.0, 20.0, 21.0))].tolist()) == {1.0, 2.0}

    def test_non_finite_coordinates_are_dropped(self):
        """``_PointIndex`` drops points whose latitude or longitude is NaN or infinite when it is built.

        A point with no valid location cannot be binned or placed under a footprint, and keeping it would put
        an unlocatable value into the index.

        Three points are indexed, one with a NaN latitude and one with an infinite longitude; only the valid
        point remains, with its value.
        """
        points = PointSamples(
            lats=np.array([0.5, np.nan, 0.6]), lons=np.array([0.5, 0.5, np.inf]), values=np.array([[1.0, 2.0, 3.0]])
        )
        index = _PointIndex(points)
        assert index.n_points == 1
        assert index.values.tolist() == [[1.0]]

    def test_nat_times_are_dropped(self):
        """``_PointIndex`` drops points whose time is NaT when the cloud carries per-sample times.

        A sample with no time cannot be matched to a footprint time, so it must not reach the time selection.

        Two co-located points are indexed, one with a valid time and one with NaT; the index holds one point.
        """
        points = PointSamples(
            lats=np.array([0.5, 0.5]),
            lons=np.array([0.5, 0.5]),
            values=np.array([[1.0, 2.0]]),
            times=np.array([_T0, np.datetime64("NaT")], dtype="datetime64[ns]"),
        )
        assert _PointIndex(points).n_points == 1

    @pytest.mark.parametrize(("lat", "lon"), [(0.5, 200.0), (95.0, 0.5), (0.5, -180.5)])
    def test_out_of_range_coordinates_raise(self, lat, lon):
        """``_PointIndex`` raises ``ValueError`` for a point outside latitude [-90, 90] or longitude [-180, 180].

        The bins clip a coordinate into the edge bin, but the query masks on the coordinate itself, so a point
        a reader returned on a 0..360 axis would be indexed and then never served, and the footprints over it
        would lose their samples with no error.

        The parameters place one point east of 180 (a 0..360 longitude), one north of the pole and one west of
        -180; building the index must raise a message pointing at the reader's [-180, 180] contract.
        """
        points = PointSamples(
            lats=np.array([10.0, lat]), lons=np.array([20.0, lon]), values=np.array([[1.0, 2.0]], dtype=np.float32)
        )
        with pytest.raises(ValueError, match=r"1 of 2 points lie outside .*\[-180, 180\]"):
            _PointIndex(points)

    def test_points_on_the_upper_edges_are_indexed_and_served(self):
        """``_PointIndex`` keeps a point at latitude 90 or longitude 180 and serves it to a box reaching that edge.

        Both values are valid coordinates that fall one past the last bin; the range check must accept them and the
        bin clip file them in the last bin, or the pole and the antimeridian would lose their samples.

        Points at the North Pole and on the antimeridian are indexed, and a box touching each edge serves it.
        """
        points = PointSamples(
            lats=np.array([90.0, 10.0]), lons=np.array([0.0, 180.0]), values=np.array([[1.0, 2.0]], dtype=np.float32)
        )
        index = _PointIndex(points)
        assert index.values[0, index.query(BoundingBox(89.5, 90.0, -1.0, 1.0))].tolist() == [1.0]
        assert index.values[0, index.query(BoundingBox(9.5, 10.5, 179.0, 180.0))].tolist() == [2.0]

    def test_empty_query(self):
        """``_PointIndex.query`` returns an empty index array for a box that holds no points.

        An empty footprint must come back as zero samples rather than an error, so the caller can score it as
        having no coverage.

        A sparse cloud of 100 random points is indexed and a box 0.001 degree across is queried; the result
        has size zero.
        """
        rng = np.random.default_rng(0)
        index = _PointIndex(_random_points(rng, 100))
        # A box with no points (the random cloud is sparse at this scale).
        assert index.query(BoundingBox(0.0, 0.001, 0.0, 0.001)).size == 0


class TestSplitDateline:
    def test_plain_box_is_returned_whole(self):
        """``split_dateline`` returns a box that does not cross the antimeridian unchanged, as a one-element list.

        Only a wrapping box needs splitting; altering a plain box would change which samples a footprint
        receives.

        A box from 10 to 11 degrees longitude is split and the result must be a list holding that same box.
        """
        bbox = BoundingBox(0.0, 1.0, 10.0, 11.0)
        assert split_dateline(bbox) == [bbox]

    def test_wrapping_box_splits_into_west_and_east(self):
        """``split_dateline`` splits a wrapping box into a west half ending at 180 and an east half from -180.

        Readers hold longitudes in [-180, 180], so a box given in the [0, 360) form must be cut into two plain
        boxes before either can be matched against the data.

        A wrapping box from 179 to 181 degrees is split; the halves must span 179 to 180 and -180 to -179.
        """
        west, east = split_dateline(BoundingBox(0.0, 1.0, 179.0, 181.0, wraps_dateline=True))
        assert (west.lon_min, west.lon_max) == (179.0, 180.0)
        assert (east.lon_min, east.lon_max) == (-180.0, -179.0)


class TestInBox:
    def test_edges_are_inside(self):
        """``in_box`` marks points inside a plain box, edges included, and points outside it as outside.

        Every reader decides which samples a footprint receives with this mask; an exclusive edge would drop a
        sample sitting exactly on the box boundary, and a loose one would leak samples from a neighbor.

        Tests the four corners and the center of a 10..11 N, 20..21 E box (inside) and points just past each edge
        (outside).
        """
        bbox = BoundingBox(10.0, 11.0, 20.0, 21.0)
        lats = np.array([10.0, 10.0, 11.0, 11.0, 10.5, 9.99, 11.01, 10.5, 10.5])
        lons = np.array([20.0, 21.0, 20.0, 21.0, 20.5, 20.5, 20.5, 19.99, 21.01])
        assert in_box(lats, lons, bbox).tolist() == [True] * 5 + [False] * 4


class TestGridQuery:
    def test_slice_is_row_major_and_paired(self):
        """``StaticReader.samples_in`` on a grid serves the grid points inside the box, flattened row by row.

        Each served value must stay paired with its own latitude and longitude, or the weigher would weight
        values at the wrong locations.

        A 1 degree global test grid encoding each cell's row and column in its value is queried with a box lying
        strictly between four grid points (0.1 degree inside each), so it is the half-cell padding that serves
        them; the test asserts the four latitudes, longitudes and values in row-major order, the float32 dtype, no
        times, and the reader key as ``source``.
        """
        reader = _GridReader([UNREAD_GRANULE])
        samples = reader.samples_in(BoundingBox(0.6, 1.4, 10.6, 11.4), _T0)
        assert isinstance(samples, SampleSet)
        assert samples.n_samples == 4
        np.testing.assert_array_equal(samples.lats, [0.5, 0.5, 1.5, 1.5])
        np.testing.assert_array_equal(samples.lons, [10.5, 11.5, 10.5, 11.5])
        # value = 1000 * lat_index + lon_index; lat 0.5 is index 90, lon 10.5 is index 190.
        np.testing.assert_array_equal(samples.values[0], [90190, 90191, 91190, 91191])
        assert samples.values.dtype == np.float32
        assert samples.times is None
        assert samples.source == "_base_test_grid"

    def test_box_off_the_grid_serves_nothing(self):
        """A query box that holds no grid point serves an empty sample set, still shaped for every variable.

        A footprint can lie outside the grid a reader holds; the query must then serve nothing rather than fail or serve
        points from outside the box.

        A one-variable reader holding a 2 x 2 grid near the equator is queried at 58 to 60 degrees south, 170 to 172
        degrees east, and must serve zero samples with values shaped ``(1, 0)``.
        """
        grid = GridSamples(
            lat_axis=np.array([0.5, 1.5]), lon_axis=np.array([10.5, 11.5]), data=np.ones((1, 2, 2), np.float32)
        )
        samples = _HeldReader(grid).samples_in(BoundingBox(-60.0, -58.0, 170.0, 172.0), _T0)
        assert samples.n_samples == 0
        assert samples.values.shape == (1, 0)

    def test_grid_slice_includes_points_on_the_box_edges(self):
        """The grid slice behind ``samples_in`` keeps grid points lying exactly on the box's edges.

        Footprint boxes are built edge to edge, so a grid point on a shared edge must be served to both boxes; an
        exclusive slice would drop it from every footprint.

        Calls the unpadded slice directly (``samples_in`` would pad the edge points inside the box) with a box whose
        four corners are grid points, and asserts all four are returned.
        """
        reader = _GridReader([UNREAD_GRANULE])
        lats, lons, _, _ = reader._box_samples(reader._native, BoundingBox(0.5, 1.5, 10.5, 11.5))
        np.testing.assert_array_equal(lats, [0.5, 0.5, 1.5, 1.5])
        np.testing.assert_array_equal(lons, [10.5, 11.5, 10.5, 11.5])

    def test_box_beyond_the_padding_is_empty(self):
        # A 1 km-cell reader pads by 0.0045 deg: a box 0.4 deg from every point serves nothing,
        # a box around a point serves it.
        """The query padding is only half a native cell, so points farther than that from the box are not served.

        Padding wider than the cell would pull in samples whose cells do not touch the footprint.

        A 1 km point reader (padding about 0.0045 degree) with two points is queried with a box 0.4 degree from
        both, which serves nothing, and with a box around one point, which serves that one.
        """
        points = PointSamples(lats=np.array([0.5, 1.5]), lons=np.array([10.5, 11.5]), values=np.array([[1.0, 2.0]]))
        reader = _HeldReader(points)
        assert reader.samples_in(BoundingBox(0.9, 1.1, 10.9, 11.1), _T0).n_samples == 0
        assert reader.samples_in(BoundingBox(0.4, 0.6, 10.4, 10.6), _T0).n_samples == 1

    def test_dateline_box_serves_both_halves(self):
        """``samples_in`` serves grid points from both sides of the antimeridian for a box that wraps it.

        A footprint straddling the dateline covers ground on both ends of the [-180, 180] longitude axis, and
        serving only one half would lose the other half of its samples.

        A wrapping box from 179 to 181 degrees is queried on the 1 degree test grid; the served longitudes must
        be the two columns on each side of the line, including the half-cell padding.
        """
        reader = _GridReader([UNREAD_GRANULE])
        samples = reader.samples_in(BoundingBox(0.0, 1.0, 179.0, 181.0, wraps_dateline=True), _T0)
        # Both halves, each padded by half a cell (0.5 deg) outward.
        assert set(samples.lons.tolist()) == {178.5, 179.5, -179.5, -178.5}

    def test_padding_across_the_antimeridian_wraps(self):
        # A plain box ending at 180.0 pads to 180.5: the padded box wraps and the first
        # column east of the line is served too.
        """When padding pushes a plain box past 180 degrees, ``samples_in`` wraps it and serves columns east of it.

        A box that ends at the antimeridian still overlaps cells centered just across it; dropping the part
        of the padded box beyond 180 would lose those cells.

        A plain box from 179.2 to 180 degrees is queried on the 1 degree test grid; the served longitudes must
        be 179.5 and -179.5.
        """
        reader = _GridReader([UNREAD_GRANULE])
        samples = reader.samples_in(BoundingBox(0.0, 1.0, 179.2, 180.0), _T0)
        assert set(samples.lons.tolist()) == {179.5, -179.5}

    def test_polar_box_spans_every_longitude(self):
        """``samples_in`` serves every longitude for a box flagged as enclosing a pole.

        A footprint that covers a pole surrounds it in longitude, so every grid column near the pole lies under
        it.

        A polar box from 89 to 90 degrees latitude is queried on the 1 degree test grid; the padding reaches the
        88.5 row, so two full rows of 360 points (720 samples) must be served.
        """
        reader = _GridReader([UNREAD_GRANULE])
        samples = reader.samples_in(BoundingBox(89.0, 90.0, -180.0, 180.0, is_polar=True), _T0)
        # Two latitude rows (89.5 and, through the padding, 88.5) at every longitude.
        assert samples.n_samples == 720

    @pytest.mark.parametrize(
        ("bbox", "expected_lats", "expected_lons"),
        [
            pytest.param(
                BoundingBox(86.2, 86.8, 10.2, 29.8, is_polar=True),
                {86.5},
                {lon + 0.5 for lon in range(1, 39)},
                id="near-pole",
            ),
            pytest.param(
                BoundingBox(89.6, 89.9, 0.0, 10.0, is_polar=True),
                {89.5},
                {lon + 0.5 for lon in range(-180, 180)},
                id="pad-reaches-around",
            ),
        ],
    )
    def test_near_pole_box_is_padded_in_longitude(self, bbox, expected_lats, expected_lons):
        """``samples_in`` pads a box near a pole in longitude, by half a cell measured at its poleward edge.

        A box flagged polar need not enclose the pole, and near a pole half a cell spans many degrees of longitude;
        without that padding the cells on the box's east and west rims are never served and are scored as missing.

        On the 1 degree test grid: a box at 86.2..86.8 N, 10.2..29.8 E pads by 0.5 / cos(86.8) = 8.96 degrees, so
        columns 1.5 through 38.5 of the 86.5 row are served; a box at 89.6..89.9 N, whose pad exceeds 180 degrees,
        serves every column of the 89.5 row.
        """
        reader = _GridReader([UNREAD_GRANULE])
        samples = reader.samples_in(bbox, _T0)
        assert set(samples.lats.tolist()) == expected_lats
        assert set(samples.lons.tolist()) == expected_lons

    def test_daily_reader_ignores_time(self):
        """A ``DAILY`` reader serves the same samples for any footprint time, including NaT.

        A daily source has one value per location for the whole period, so the footprint time must neither
        change the result nor be required.

        The same box is queried at three times (noon, 20 hours later and NaT) and the served values must be
        identical.
        """
        reader = _GridReader([UNREAD_GRANULE])
        a = reader.samples_in(BoundingBox(0.0, 1.0, 10.0, 11.0), _T0)
        b = reader.samples_in(BoundingBox(0.0, 1.0, 10.0, 11.0), _T0 + np.timedelta64(20, "h"))
        np.testing.assert_array_equal(a.values, b.values)
        c = reader.samples_in(BoundingBox(0.0, 1.0, 10.0, 11.0), np.datetime64("NaT"))
        np.testing.assert_array_equal(a.values, c.values)


class TestBoxQueriedNative:
    def test_served_through_samples_in_padded_and_split(self):
        """A box-queried native gets padded, antimeridian-split boxes from ``samples_in`` and its samples are served.

        A projected source answers box queries itself and expects plain boxes inside [-180, 180]; it must still
        get the same padding and dateline handling as a grid or point cloud.

        A wrapping box is queried on a reader holding a recording box-queried stub; the test asserts two plain
        queries were made, the latitude range was widened, the samples from both halves are served with their
        values, and the declared resolution is reported.
        """
        holder = _BoxHolder()
        reader = _HeldReader(holder)
        samples = reader.samples_in(BoundingBox(0.0, 1.0, 179.0, 181.0, wraps_dateline=True), _T0)
        # Two halves queried, each inside [-180, 180] and padded by half a 1 km cell.
        assert len(holder.queries) == 2
        assert all(-180.0 <= q.lon_min <= q.lon_max <= 180.0 for q in holder.queries)
        assert holder.queries[0].lat_min < 0.0 < 1.0 < holder.queries[0].lat_max
        assert set(samples.lons.tolist()) == {179.25, 179.75, -179.75, -179.25}
        np.testing.assert_array_equal(samples.values[0], samples.lons.astype(np.float32))
        assert samples.resolution_km == 1.0

    def test_native_is_loaded_once_and_held_as_returned(self, monkeypatch):
        """A ``StaticReader`` loads its box-queried native once and holds that object, unwrapped, across queries.

        The projected form exists so the source is never flattened to one point per pixel; reloading it per query
        would repeat the read for every footprint, and wrapping or copying it would bring back the memory cost it
        avoids.

        Counts calls to the reader's loader across two box queries and asserts it ran once and that the held native
        is the very stub object it returned.
        """
        holder = _BoxHolder()
        reader = _HeldReader(holder)
        loads = []
        monkeypatch.setattr(reader, "_load_native", lambda: loads.append(1) or holder)
        reader.samples_in(BoundingBox(0.0, 1.0, 0.0, 1.0), _T0)
        reader.samples_in(BoundingBox(5.0, 6.0, 5.0, 6.0), _T0)
        assert len(loads) == 1
        assert reader._native is holder

    def test_unknown_native_type_from_native_for_raises(self, monkeypatch):
        # A reader whose _native_for hands the query an unrecognized object.
        """The box query itself raises ``TypeError`` for a native of unsupported type handed to it by ``_native_for``.

        The load-time type check lives in ``StaticReader._native``; a native reaching the query by any other
        route must still stop the run rather than serve nothing.

        ``_native_for`` is patched to return a bare ``object``, and the query must raise a message naming the
        type ``object``.
        """
        reader = _HeldReader(_BoxHolder())
        monkeypatch.setattr(reader, "_native_for", lambda time: (object(),))
        with pytest.raises(TypeError, match="native data of type object"):
            reader.samples_in(BoundingBox(0.0, 1.0, 0.0, 1.0), _T0)


class TestPreload:
    def test_static_reader_loads_its_source_once(self, monkeypatch):
        """``StaticReader.preload`` loads the source, and the query that follows reuses it.

        The process pool preloads every source before forking so the workers share one loaded copy; a preload that
        did not hold the data would leave each worker loading its own.

        Counts loader calls across a preload and a box query and asserts one load.
        """
        holder = _BoxHolder()
        reader = _HeldReader(holder)
        loads = []
        monkeypatch.setattr(reader, "_load_native", lambda: loads.append(1) or holder)
        reader.preload()
        assert len(loads) == 1
        reader.samples_in(BoundingBox(0.0, 1.0, 0.0, 1.0), _T0)
        assert len(loads) == 1

    def test_stepped_reader_loads_nothing(self):
        """A reader that loads by time step loads no step on ``preload``.

        Which step a run needs depends on the footprint times, so loading one ahead of the queries would load the
        wrong one.

        Preloads a stepped reader and asserts its step loader was never called.
        """
        reader = _StepReader()
        reader.preload()
        assert reader.loads == []

    def test_pass_reader_loads_nothing_by_default(self, tmp_path):
        """A pass reader without ``PRELOAD_GRANULES`` loads no granule on ``preload``.

        A CLDPIX day does not fit in memory, so a pass reader must load granules only as the footprints reach them.

        Preloads a pass reader over six hourly granules and asserts no granule was loaded.
        """
        reader = _GranuleReader(TestPassReaderWindow._granules(tmp_path))
        reader.preload()
        assert reader.loads == []

    def test_pass_reader_with_preload_granules_loads_each_once(self, tmp_path, monkeypatch):
        """A pass reader with ``PRELOAD_GRANULES`` loads every staged granule on ``preload``, and a query reloads none.

        The daily-grid pass readers (VIIRS AOD, NISE) hold a few granules for the whole run; loading them before the
        process pool forks lets the workers share one copy rather than each loading and indexing its own.

        Preloads six hourly granules with the flag set, asserts each loaded once, then queries and asserts no reload.
        """
        reader = _GranuleReader(TestPassReaderWindow._granules(tmp_path))
        monkeypatch.setattr(reader, "PRELOAD_GRANULES", True)
        reader.preload()
        assert sorted(p.name for p in reader.loads) == [f"granule_0{h}.nc" for h in range(6)]
        reader.samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), _T0 + np.timedelta64(2, "h"))
        assert len(reader.loads) == 6


class TestNearestPass:
    @staticmethod
    def _two_passes() -> PointSamples:
        # Pass A at 12:00 (+0..60 s), pass B twelve hours later, same ground spot.
        n = 5
        lats = np.full(2 * n, 10.5)
        lons = np.full(2 * n, 20.5)
        values = np.concatenate([np.full(n, 1.0), np.full(n, 2.0)])[np.newaxis, :].astype(np.float32)
        times = np.concatenate(
            [
                _T0 + np.arange(n) * np.timedelta64(15, "s"),
                _T0 + np.timedelta64(12, "h") + np.arange(n) * np.timedelta64(15, "s"),
            ]
        )
        return PointSamples(lats=lats, lons=lons, values=values, times=times)

    @pytest.mark.parametrize(
        ("offset", "value", "n"),
        [
            pytest.param(np.timedelta64(-10, "m"), 1.0, 5, id="before-pass-a"),
            pytest.param(np.timedelta64(40, "m"), 1.0, 5, id="after-pass-a"),
            pytest.param(np.timedelta64(11, "h"), 2.0, 5, id="before-pass-b"),
            pytest.param(np.timedelta64(6, "h"), None, 0, id="beyond-max-offset"),
        ],
    )
    def test_query_time_selects_one_pass(self, offset, value, n):
        """A ``NEAREST_PASS`` reader serves the whole pass nearest the footprint time, none past ``MAX_TIME_OFFSET``.

        Two passes over one spot can be hours apart and see different conditions, so mixing them would blend
        observations that do not describe the footprint's moment; ``PASS_WINDOW`` keeps the whole nearest pass
        rather than its single closest sample; and a pass too far from the footprint time no longer describes it.

        Two passes of five samples, 12 hours apart, cover one spot. A query 10 minutes before or 40 minutes after
        the first pass serves its five samples, a query an hour before the second serves only the second, and a
        query 6 hours after the first, past the 3 hour limit to either pass, serves nothing. Served samples carry
        their times.
        """
        reader = _HeldPassReader(self._two_passes())
        samples = reader.samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), _T0 + offset)
        assert samples.n_samples == n
        if n:
            assert set(samples.values[0].tolist()) == {value}
            assert samples.times is not None

    @staticmethod
    def _padding_and_box_passes(include_box_pass: bool) -> PointSamples:
        # 44 km spacing pads the 10..11 N, 20..21 E box by ~0.2 deg. Two samples of a pass
        # 5 min from the query sit only in that padding (11.1 N); three samples of a pass
        # 60 min away sit inside the box itself.
        lats = [11.1, 11.1] + ([10.5, 10.5, 10.5] if include_box_pass else [])
        lons = [20.4, 20.6] + ([20.3, 20.5, 20.7] if include_box_pass else [])
        values = [1.0, 1.0] + ([2.0, 2.0, 2.0] if include_box_pass else [])
        times = [_T0 + np.timedelta64(5, "m")] * 2 + ([_T0 + np.timedelta64(60, "m")] * 3 if include_box_pass else [])
        return PointSamples(
            lats=np.array(lats),
            lons=np.array(lons),
            values=np.array([values], dtype=np.float32),
            times=np.array(times, dtype="datetime64[ns]"),
            spacing_km=44.0,
        )

    def test_pass_in_the_padding_only_does_not_win(self):
        """A ``NEAREST_PASS`` reader picks its pass from samples in the footprint's box, not from the padding around it.

        The padding exists so a sample whose cell overlaps the box is served, but its PSF weight is zero; choosing the
        nearest pass from padding samples would serve a pass that contributes nothing and drop one that covers the
        footprint completely.

        Builds a 44 km-spaced reader with two samples 5 minutes from the query in the padding only (11.1 N) and three
        samples 60 minutes away inside the 10..11 N box; asserts the three in-box samples are served and the two
        padding samples are not.
        """
        reader = _HeldPassReader(self._padding_and_box_passes(include_box_pass=True))
        samples = reader.samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), _T0)
        assert samples.n_samples == 3
        assert set(samples.values[0].tolist()) == {2.0}

    def test_padding_pass_is_served_when_none_is_inside_the_box(self):
        """A ``NEAREST_PASS`` reader falls back to the padding samples when none lies in the footprint's own box.

        A footprint smaller than one native cell can hold no sample center; choosing only from samples inside the box
        would leave it with no match although a cell covers it.

        Builds the same reader with only the two padding samples (11.1 N, outside the 10..11 N box) and asserts both
        are served.
        """
        reader = _HeldPassReader(self._padding_and_box_passes(include_box_pass=False))
        samples = reader.samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), _T0)
        assert samples.n_samples == 2

    def test_footprint_between_two_passes_gets_the_nearer(self):
        """A ``NEAREST_PASS`` reader serves only the nearer pass to a footprint midway between two passes.

        The two passes' offsets from the footprint time differ by less than ``PASS_WINDOW``; a window measured on the
        offsets would admit both and average two passes, about 100 min apart, into one footprint.

        Builds three in-box samples 50 minutes before the query and three 52 minutes after it, at the same spot;
        asserts only the three samples from 50 minutes before are served.
        """
        n = 3
        times = np.concatenate([np.full(n, _T0 - np.timedelta64(50, "m")), np.full(n, _T0 + np.timedelta64(52, "m"))])
        points = PointSamples(
            lats=np.full(2 * n, 10.5),
            lons=np.full(2 * n, 20.5),
            values=np.concatenate([np.full(n, 1.0), np.full(n, 2.0)])[np.newaxis, :].astype(np.float32),
            times=times.astype("datetime64[ns]"),
        )
        samples = _HeldPassReader(points).samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), _T0)
        assert samples.n_samples == n
        assert set(samples.values[0].tolist()) == {1.0}

    def test_nat_footprint_time_raises(self):
        """A reader that selects in time raises ``ValueError`` when the footprint time is NaT.

        Without a valid time no pass can be chosen, and serving an arbitrary or empty selection would hide the
        missing time.

        A ``NEAREST_PASS`` reader is queried with a NaT time and must raise a message mentioning NaT.
        """
        reader = _HeldPassReader(self._two_passes())
        with pytest.raises(ValueError, match="NaT"):
            reader.samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), np.datetime64("NaT"))

    def test_pass_reader_without_times_raises(self):
        """A ``NEAREST_PASS`` reader whose loader returns points without times raises ``ValueError``.

        Nearest-pass selection needs a time on every sample; without one the reader could not select a pass
        and would serve the wrong data.

        A pass reader is given a one-point cloud with no times and the first query must raise a message about
        per-sample times.
        """
        points = PointSamples(lats=np.array([10.5]), lons=np.array([20.5]), values=np.array([[1.0]], dtype=np.float32))
        with pytest.raises(ValueError, match="per-sample times"):
            _HeldPassReader(points).samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), _T0)

    @pytest.mark.parametrize(
        "native",
        [
            pytest.param(_BoxHolder(), id="box-queried"),
            pytest.param(
                GridSamples(
                    lat_axis=np.array([10.0, 11.0]),
                    lon_axis=np.array([20.0, 21.0]),
                    data=np.ones((1, 2, 2), np.float32),
                ),
                id="grid",
            ),
        ],
    )
    def test_pass_reader_serving_no_times_raises(self, native):
        """A ``NEAREST_PASS`` reader whose grid or box-queried native serves no times raises ``ValueError``.

        Only a point cloud is checked for times at load; a grid carries none and a box-queried native may return
        none, and without times the query would serve every pass in the box as if it were one.

        The parameters hand a pass reader a box-queried native returning ``times=None`` and a grid; a query over
        data must raise a message about per-sample times.
        """
        with pytest.raises(ValueError, match="served no per-sample times"):
            _HeldPassReader(native).samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), _T0)


class TestNearestStep:
    def test_serves_nearest_step_and_reloads_on_change(self):
        """``SteppedGridReader`` serves the step nearest the footprint time and loads a step only when it changes.

        Footprints arrive in time order, so reloading the same step for every footprint would multiply read time,
        while serving a stale step would pair a footprint with the wrong hour.

        On hourly steps whose values equal their index, queries at 10 and 20 minutes serve step 0 and a query at
        40 minutes serves step 1; the reader's load log must be exactly ``[0, 1]``.
        """
        reader = _StepReader()
        box = BoundingBox(0.0, 1.0, 0.0, 1.0)
        first = reader.samples_in(box, _T0 + np.timedelta64(10, "m"))
        assert set(first.values[0].tolist()) == {0.0}
        again = reader.samples_in(box, _T0 + np.timedelta64(20, "m"))
        assert set(again.values[0].tolist()) == {0.0}
        # Crossing the half-hour boundary moves to step 1, loaded once.
        later = reader.samples_in(box, _T0 + np.timedelta64(40, "m"))
        assert set(later.values[0].tolist()) == {1.0}
        assert reader.loads == [0, 1]

    def test_beyond_max_offset_is_empty(self):
        """A ``NEAREST_STEP`` query farther than ``MAX_TIME_OFFSET`` from every step serves nothing and loads no step.

        A step too far from the footprint time no longer describes it, and loading a large grid only to discard
        it would waste read time.

        Hourly steps span 3 hours from noon; a query 9 hours after noon must return no samples, leave the load log
        empty, and still report the reader's declared 25 km resolution.
        """
        reader = _StepReader()
        samples = reader.samples_in(BoundingBox(0.0, 1.0, 0.0, 1.0), _T0 + np.timedelta64(9, "h"))
        assert samples.n_samples == 0
        assert reader.loads == []
        assert samples.resolution_km == 25.0

    def test_step_with_wrong_plane_count_raises(self):
        """A stepped reader whose loaded step has a different number of planes than ``VARIABLES`` raises ``ValueError``.

        Each plane is attributed to a declared variable, so a mismatch would publish values under the wrong
        variable names.

        A test reader loading two planes for its one declared variable is queried and must raise a message
        naming the step.
        """
        reader = _StepReader(planes=2)
        with pytest.raises(ValueError, match="for step"):
            reader.samples_in(BoundingBox(0.0, 1.0, 0.0, 1.0), _T0)

    @pytest.mark.parametrize(
        ("times", "match"),
        [
            (np.array([], dtype="datetime64[ns]"), "no time steps"),
            (np.array([_T0, np.datetime64("NaT")], dtype="datetime64[ns]"), "missing value"),
            (np.array([_T0, _T0 + np.timedelta64(1, "h"), _T0 + np.timedelta64(1, "h")]), "strictly ascending"),
        ],
    )
    def test_invalid_step_times_raise(self, times, match):
        """``SteppedGridReader`` raises ``ValueError`` when the staged granules' step times are unusable.

        The nearest-step search assumes a non-empty, fully valid, strictly ascending time axis; any other axis
        would pick the wrong step without notice.

        The parameters supply an empty axis, an axis with a NaT step, and an axis with a repeated time; calling
        ``nearest_step_index`` must raise the matching message for each.
        """
        reader = _StepReader(times=times)
        with pytest.raises(ValueError, match=match):
            reader.nearest_step_index(_T0)

    def test_nearest_step_index_picks_the_closer_neighbor(self):
        """``nearest_step_index`` picks the closer of the steps around a time, or ``None`` beyond ``MAX_TIME_OFFSET``.

        A footprint must be paired with the step closest to its own time, and a time too far from every step
        must not be paired at all.

        On hourly steps with a 1 hour limit, 29 minutes past the first step maps to step 0, 31 minutes maps to
        step 1, and 2 hours before the first step maps to ``None``.
        """
        reader = _StepReader()
        assert reader.nearest_step_index(_T0 + np.timedelta64(29, "m")) == 0
        assert reader.nearest_step_index(_T0 + np.timedelta64(31, "m")) == 1
        assert reader.nearest_step_index(_T0 - np.timedelta64(2, "h")) is None

    def test_nearest_step_index_of_nat_raises(self):
        """``nearest_step_index`` raises ``ValueError`` for a NaT time instead of returning a step.

        Every comparison with NaT is false, so the offset check would pass and a missing time would be paired with
        a real step; ``samples_in`` guards this, but the method is public.

        The hourly test reader is asked for the step nearest NaT and must raise a message mentioning NaT, loading
        no step.
        """
        reader = _StepReader()
        with pytest.raises(ValueError, match="NaT"):
            reader.nearest_step_index(np.datetime64("NaT"))
        assert reader.loads == []


_ABSTRACT_CASES = [
    pytest.param(base, policy, name, id=f"{base.__name__}-{name}")
    for base, policy in (
        (StaticReader, {"TIME_MATCH": TimeMatch.DAILY}),
        (SteppedGridReader, {"MAX_TIME_OFFSET": np.timedelta64(1, "h")}),
    )
    for name in sorted(base.__abstractmethods__)
]


class TestRegistrationValidation:
    def test_cannot_instantiate_abstract_classes(self):
        """The abstract bases ``AncillaryReader`` and ``StaticReader`` cannot be instantiated.

        Readers must subclass a base and supply its loader; an instance of a base would have no data to serve.

        Instantiating each base directly must raise ``TypeError``.
        """
        with pytest.raises(TypeError, match="abstract"):
            AncillaryReader([UNREAD_GRANULE])  # type: ignore[abstract]
        with pytest.raises(TypeError, match="abstract"):
            StaticReader([UNREAD_GRANULE])  # type: ignore[abstract]

    @pytest.mark.parametrize(("base", "policy", "missing"), _ABSTRACT_CASES)
    def test_reader_missing_one_abstract_method_cannot_be_instantiated(self, base, policy, missing):
        """A reader that omits any one abstract method fails at instantiation, before the method could be called.

        A reader missing its loader would otherwise fail only on its first query, far from the definition at
        fault; it must also stay out of the registry so it is never selected for processing.

        The parameters cover each abstract method of ``StaticReader`` and ``SteppedGridReader``; a subclass
        defining all the others is built, and the test asserts only the omitted method remains abstract, the
        class is not registered, and instantiating it raises a ``TypeError`` naming the method.
        """
        namespace = {
            "READER_KEY": f"_base_test_missing{missing}",
            "PRODUCT_ID": DataProductIdentifier.anc_era5_single_level,
            "INSTRUMENT": "FAKE",
            "RESOLUTION_KM": 1.0,
            "VARIABLES": (_SPEC,),
            **policy,
            **{name: lambda self, *args: None for name in base.__abstractmethods__ if name != missing},
        }
        incomplete = type(base)(f"_Missing{missing}", (base,), namespace)

        assert incomplete.__abstractmethods__ == frozenset({missing})
        assert namespace["READER_KEY"] not in ReaderRegistry.list_readers()
        with pytest.raises(TypeError, match=missing):
            incomplete("unused.nc")

    @pytest.mark.parametrize(
        ("base", "attrs", "match"),
        [
            pytest.param(
                StaticReader, {"TIME_MATCH": TimeMatch.DAILY, "INSTRUMENT": None}, "INSTRUMENT", id="no-instrument"
            ),
            pytest.param(StaticReader, {}, "TIME_MATCH", id="no-time-match"),
            pytest.param(SteppedGridReader, {}, "MAX_TIME_OFFSET", id="step-no-max-offset"),
            pytest.param(
                StaticReader,
                {"TIME_MATCH": TimeMatch.NEAREST_PASS, "MAX_TIME_OFFSET": np.timedelta64(1, "h")},
                "PASS_WINDOW",
                id="pass-no-window",
            ),
            pytest.param(
                StaticReader,
                {"TIME_MATCH": TimeMatch.NEAREST_AT_LOCATION},
                "MAX_TIME_OFFSET",
                id="at-location-no-max-offset",
            ),
            pytest.param(
                StaticReader,
                {
                    "TIME_MATCH": TimeMatch.NEAREST_AT_LOCATION,
                    "MAX_TIME_OFFSET": np.timedelta64(1, "D"),
                    "PASS_WINDOW": np.timedelta64(6, "h"),
                },
                "set PASS_WINDOW = None",
                id="at-location-with-pass-window",
            ),
            pytest.param(
                StaticReader,
                {"TIME_MATCH": TimeMatch.DAILY, "MAX_TIME_OFFSET": np.timedelta64(1, "h")},
                "daily",
                id="daily-with-max-offset",
            ),
            pytest.param(
                StaticReader,
                {"TIME_MATCH": TimeMatch.DAILY, "PASS_WINDOW": np.timedelta64(15, "m")},
                "daily",
                id="daily-with-pass-window",
            ),
            pytest.param(
                StaticReader,
                {"TIME_MATCH": TimeMatch.DAILY, "GRANULE_DATE_WINDOW": np.timedelta64(1, "D")},
                "granule_span",
                id="date-window-no-span",
            ),
            pytest.param(
                PassReader,
                {"MAX_TIME_OFFSET": np.timedelta64(3, "h")},
                "granule_span",
                id="pass-reader-default-window-no-span",
            ),
            pytest.param(
                StaticReader,
                {
                    "TIME_MATCH": TimeMatch.DAILY,
                    "GRANULE_DATE_WINDOW": None,
                    "GRANULE_DATE_SHIFT": np.timedelta64(1, "D"),
                },
                "GRANULE_DATE_SHIFT",
                id="date-shift-no-window",
            ),
        ],
    )
    def test_inconsistent_class_attributes_are_rejected(self, request, base, attrs, match):
        """Defining a concrete reader whose class attributes are missing or inconsistent raises ``TypeError``.

        The checks run when the class is created, so the mistake surfaces when the reader's module is imported,
        before any footprint is processed: without ``INSTRUMENT`` output variables have no stated source; without
        ``TIME_MATCH`` the reader cannot select samples in time; a nearest-step or nearest-pass reader needs
        ``MAX_TIME_OFFSET`` to bound the pairing, and a nearest-pass one ``PASS_WINDOW`` to keep a pass together;
        a nearest-at-location reader needs ``MAX_TIME_OFFSET`` and keeps no pass, so a ``PASS_WINDOW`` it declared
        would be silently ignored; and a daily reader applies no time selection, so a declared window would be
        silently ignored. A reader with a ``GRANULE_DATE_WINDOW`` (every reader by default) must implement
        ``granule_span``, or the runner could not check its granules' dates; one with no window has no dates checked,
        so a ``GRANULE_DATE_SHIFT`` it declared would be silently ignored.

        Each case builds a reader class from its base with every other required attribute and method and must fail
        with a message naming the attribute or method at fault (or mentioning daily).
        """
        namespace = {
            "READER_KEY": f"_base_test_{request.node.callspec.id}",
            "PRODUCT_ID": DataProductIdentifier.anc_era5_single_level,
            "INSTRUMENT": "FAKE",
            "RESOLUTION_KM": 1.0,
            "VARIABLES": (_SPEC,),
            **{name: lambda self, *args: None for name in base.__abstractmethods__},
            **attrs,
        }
        with pytest.raises(TypeError, match=match):
            type(base)("_Inconsistent", (base,), namespace)

    @pytest.mark.parametrize(
        "attrs",
        [
            pytest.param(
                {
                    "granule_span": classmethod(
                        lambda cls, path: (np.datetime64("2026-06-11", "ns"), np.datetime64("2026-06-12", "ns"))
                    )
                },
                id="window-with-span",
            ),
            pytest.param({"GRANULE_DATE_WINDOW": None}, id="no-window-no-span"),
        ],
    )
    def test_reader_with_a_span_or_no_window_registers(self, monkeypatch, request, attrs):
        """A reader that implements ``granule_span``, or sets ``GRANULE_DATE_WINDOW = None``, is registered."""
        monkeypatch.setattr(ReaderRegistry, "_registry", dict(ReaderRegistry._registry))
        key = f"_base_test_{request.node.callspec.id}"
        namespace = {
            "READER_KEY": key,
            "PRODUCT_ID": DataProductIdentifier.anc_era5_single_level,
            "INSTRUMENT": "FAKE",
            "RESOLUTION_KM": 1.0,
            "VARIABLES": (_SPEC,),
            "TIME_MATCH": TimeMatch.DAILY,
            "_load_native": lambda self: None,
            **attrs,
        }
        reader = type(StaticReader)("_Dated", (StaticReader,), namespace)

        assert ReaderRegistry.get(key) is reader

    def test_base_granule_span_raises_not_implemented(self):
        """A reader exempt from the date check reports no span: the base ``granule_span`` raises."""
        assert _GridReader.GRANULE_DATE_WINDOW is None
        with pytest.raises(NotImplementedError, match="_GridReader"):
            _GridReader.granule_span(UNREAD_GRANULE)


def _level_spec(name: str, aggregation: str = "weighted_mean") -> VariableSpec:
    """A FMATCH-CAM spec; a weighted-mean one carries a standard deviation."""
    return VariableSpec(
        name=name,
        dtype="float32",
        aggregation=aggregation,
        modes=frozenset({OperationalMode.CAM}),
        standard_deviation=aggregation == "weighted_mean",
    )


def _stack(name: str, members: tuple[str, ...]) -> ProductStack:
    return ProductStack(
        name=name, dimension="PRESSURE_LEVEL", coordinate_values=tuple(range(len(members))), members=members
    )


_STACKED_SPECS = (
    _level_spec("t_1"),
    _level_spec("t_2"),
    _level_spec("c_1", "weighted_mode"),
    _level_spec("u"),
    VariableSpec(
        name="t_imager",
        dtype="float32",
        aggregation="weighted_mean",
        modes=frozenset({OperationalMode.IMAGER}),
        standard_deviation=True,
    ),
)


class _Stacked(StaticReader):
    """Stacks the continuous ``t_1``/``t_2`` into ``t``."""

    READER_KEY = "_base_test_stacked"

    PRODUCT_ID = DataProductIdentifier.anc_era5_single_level
    INSTRUMENT = "FAKE"
    GRANULE_DATE_WINDOW = None
    RESOLUTION_KM = 1.0
    TIME_MATCH = TimeMatch.DAILY
    VARIABLES = _STACKED_SPECS
    PRODUCT_STACKS = (_stack("t", ("t_1", "t_2")),)

    def _load_native(self):
        raise NotImplementedError


class _CategoricalStack(StaticReader):
    """Stacks only the categorical ``c_1`` into ``c``."""

    READER_KEY = "_base_test_categorical_stack"

    PRODUCT_ID = DataProductIdentifier.anc_era5_single_level
    INSTRUMENT = "FAKE"
    GRANULE_DATE_WINDOW = None
    RESOLUTION_KM = 1.0
    TIME_MATCH = TimeMatch.DAILY
    VARIABLES = _STACKED_SPECS
    PRODUCT_STACKS = (_stack("c", ("c_1",)),)

    def _load_native(self):
        raise NotImplementedError


class TestProductStacks:
    def test_continuous_stack_gains_standard_deviation_stack(self):
        """``product_stacks`` follows a stack of specs that carry a standard deviation with a stack of the companions.

        A stacked variable whose members report their within-footprint spread needs a stacked companion along the
        same dimension, or the spread of each level would be dropped from the product.

        A reader stacking ``t_1``/``t_2`` must return the declared stack, then ``t_Standard_Deviation`` over
        ``t_1_Standard_Deviation``/``t_2_Standard_Deviation`` with the same dimension and coordinate values.
        """
        declared, companion = _Stacked.product_stacks()
        assert declared == _Stacked.PRODUCT_STACKS[0]
        assert companion == ProductStack(
            name="t_Standard_Deviation",
            dimension="PRESSURE_LEVEL",
            coordinate_values=(0, 1),
            members=("t_1_Standard_Deviation", "t_2_Standard_Deviation"),
        )

    def test_categorical_stack_has_no_standard_deviation_stack(self):
        """A stack of mode-aggregated specs gets no standard-deviation stack.

        A categorical spec has no standard-deviation companion, so a companion stack would name variables the reader
        never produces.

        A reader stacking only the categorical ``c_1`` must return just that stack.
        """
        assert _CategoricalStack.product_stacks() == _CategoricalStack.PRODUCT_STACKS

    @pytest.mark.parametrize(
        ("stacks", "message"),
        [
            pytest.param((_stack("t", ("t_1", "t_9")),), "not among", id="unknown-member"),
            pytest.param((_stack("u", ("t_1", "t_2")),), "has the name", id="name-collides"),
            pytest.param((_stack("m", ("t_1", "c_1")),), "mixes members", id="mixed-companions"),
            pytest.param((_stack("a", ("t_1",)), _stack("b", ("t_1", "t_2"))), "more than one", id="stacked-twice"),
            pytest.param((_stack("d", ("t_1", "t_imager")),), "different modes", id="mixed-modes"),
        ],
    )
    def test_invalid_stacks_are_rejected_at_import(self, stacks, message):
        """A ``PRODUCT_STACKS`` declaration the product cannot be built from raises ``TypeError`` at class creation.

        A stack naming a spec the reader does not produce would leave a level empty, a stack named like a product
        spec would put two variables of one name in the product, a stack mixing continuous and categorical specs
        would have a companion stack with gaps, a spec in two stacks would be published twice, and a stack whose
        members belong to different products would be partly empty in the products only some members belong to.

        Each case defines a reader with the bad declaration inside ``pytest.raises`` and matches the message naming
        the defect.
        """
        with pytest.raises(TypeError, match=message):

            class _BadStacks(StaticReader):
                READER_KEY = "_base_test_bad_stacks"
                PRODUCT_ID = DataProductIdentifier.anc_era5_single_level
                INSTRUMENT = "FAKE"
                GRANULE_DATE_WINDOW = None
                RESOLUTION_KM = 1.0
                TIME_MATCH = TimeMatch.DAILY
                VARIABLES = _STACKED_SPECS
                PRODUCT_STACKS = stacks

                def _load_native(self):
                    raise NotImplementedError

        assert "_base_test_bad_stacks" not in ReaderRegistry.list_readers()


class TestLoadedShapeValidation:
    @pytest.mark.parametrize(
        ("native", "exc", "match"),
        [
            pytest.param(
                PointSamples(lats=np.array([0.5]), lons=np.array([0.5]), values=np.zeros((2, 1), dtype=np.float32)),
                ValueError,
                "variable rows",
                id="points-wrong-rows",
            ),
            pytest.param(
                GridSamples(
                    lat_axis=np.array([0.0, 1.0]),
                    lon_axis=np.array([0.0, 1.0]),
                    data=np.zeros((2, 2, 2), dtype=np.float32),
                ),
                ValueError,
                "variable planes",
                id="grid-wrong-planes",
            ),
            pytest.param(
                _BoxHolder(n_variables=2), ValueError, "box-queried native with 2 variables", id="box-wrong-n-variables"
            ),
            pytest.param({}, TypeError, "native data of type dict", id="unsupported-type"),
        ],
    )
    def test_loaded_native_is_validated(self, native, exc, match):
        """A loaded native that does not fit the reader's ``VARIABLES``, or is of no supported type, stops the query.

        Each value row or plane is attributed to a declared variable, so a count mismatch would publish values under
        the wrong variable names; and the base class only knows how to query grids, point clouds and box-queried
        natives, so anything else is a programming error in the reader that must stop the run rather than serve
        nothing.

        A one-variable daily reader is handed, in turn, a point cloud with two value rows, a grid with two planes, a
        box-queried native with two variables (each ``ValueError``) and a ``dict`` (``TypeError``); the first query
        must raise the matching message.
        """
        with pytest.raises(exc, match=match):
            _HeldReader(native).samples_in(BoundingBox(0.0, 1.0, 0.0, 1.0), _T0)


class TestProductVariableSpecs:
    def test_variables_setting_standard_deviation_get_a_companion(self):
        """``product_variable_specs`` adds a ``_Standard_Deviation`` companion after each variable that asks for one.

        A continuous field reports its spread within the footprint only where its spec sets ``standard_deviation``;
        the derived ``ADDITIONAL_PRODUCT_VARIABLES`` follow the read ones.

        A reader declaring a mean-aggregated variable with the flag, one without it and a mode-aggregated variable,
        plus one additional variable, must report, in order, the flagged variable, its companion, the unflagged one,
        the mode variable, and the additional one.
        """
        flagged = VariableSpec(
            name="v",
            dtype="float32",
            aggregation="weighted_mean",
            modes=frozenset({OperationalMode.CAM}),
            standard_deviation=True,
        )
        unflagged = VariableSpec(
            name="w", dtype="float32", aggregation="weighted_mean", modes=frozenset({OperationalMode.CAM})
        )
        categorical = VariableSpec(
            name="c", dtype="int16", aggregation="weighted_mode", modes=frozenset({OperationalMode.CAM}), n_categories=4
        )
        ranked = VariableSpec(
            name="c_primary",
            dtype="int16",
            aggregation="weighted_mode_primary",
            modes=frozenset({OperationalMode.CAM}),
            n_categories=4,
        )

        class _Companions(_GridReader):
            READER_KEY = "_base_test_companions"
            PRODUCT_ID = DataProductIdentifier.anc_era5_single_level
            VARIABLES = (flagged, unflagged, categorical)
            ADDITIONAL_PRODUCT_VARIABLES = (ranked,)

        names = [spec.name for spec in _Companions.product_variable_specs()]
        assert names == ["v", "v_Standard_Deviation", "w", "c", "c_primary"]


class TestFilePaths:
    def test_file_paths_holds_the_staged_granules_in_order(self, tmp_path):
        """``file_paths`` holds every staged granule, in the order given.

        A reader that reads several days' granules must see each of them; one dropped would leave a day unread.

        A reader built from two paths reports both, in order.
        """
        (tmp_path / "a.nc").touch()
        (tmp_path / "b.nc").touch()
        reader = _GridReader([tmp_path / "a.nc", tmp_path / "b.nc"])
        assert reader.file_paths == (tmp_path / "a.nc", tmp_path / "b.nc")

    def test_no_file_raises(self):
        """Constructing a reader with no staged granule raises ``ValueError``.

        A reader with nothing to read would otherwise fail later, or serve nothing, far from the staging step
        at fault.

        A reader built from an empty list must raise a message saying at least one granule is needed.
        """
        with pytest.raises(ValueError, match="at least one"):
            _GridReader([])

    def test_missing_paths_raise_file_not_found(self, tmp_path):
        """Constructing a reader with staged paths that are not files raises ``FileNotFoundError`` naming each.

        A granule missing from staging must stop the run where the paths are handed over, naming every missing file
        so one fix stages them all, rather than at the first footprint that needs it.

        One existing and two absent paths are passed; the message must name the reader class and both absent paths,
        and not the existing one.
        """
        present = tmp_path / "present.nc"
        present.touch()
        absent = [tmp_path / "absent1.nc", tmp_path / "absent2.nc"]
        with pytest.raises(FileNotFoundError) as excinfo:
            _GridReader([present, *absent])
        message = str(excinfo.value)
        assert "_GridReader" in message
        assert all(str(path) in message for path in absent)
        assert str(present) not in message

    def test_directory_is_not_a_granule(self, tmp_path):
        """A staged path that is a directory raises ``FileNotFoundError``.

        A granule is a file; a directory staged in its place would fail later inside the format library.

        The test directory itself is passed as the one granule.
        """
        with pytest.raises(FileNotFoundError, match="not existing files"):
            _GridReader([tmp_path])

    @pytest.mark.parametrize("bare", [str(UNREAD_GRANULE), UNREAD_GRANULE], ids=["str", "Path"])
    def test_bare_path_raises_type_error(self, bare):
        """A single ``str`` or ``Path`` in place of a sequence raises ``TypeError`` saying to wrap it in a list.

        A ``str`` is itself a sequence, so it would otherwise be read as one path per character.

        Parametrized over a ``str`` and a ``Path`` naming an existing file.
        """
        with pytest.raises(TypeError, match="Wrap it in a list"):
            _GridReader(bare)  # type: ignore[arg-type]

    @pytest.mark.parametrize("key", sorted(set().union(*FMATCH_MODE_READERS.values())))
    def test_every_reader_rejects_a_missing_granule(self, key, tmp_path):
        """Every production reader raises ``FileNotFoundError`` at construction for a granule that does not exist.

        The check lives in ``AncillaryReader.__init__``; a reader whose own constructor skipped the base one would
        defer the failure to its first query.

        Parametrized over every reader that contributes to a product; each is built over one absent path.
        """
        reader_cls = ReaderRegistry.get(key)
        with pytest.raises(FileNotFoundError, match=reader_cls.__name__):
            reader_cls([tmp_path / "absent"])


class TestPassReaderWindow:
    """A pass reader holds only the granules within MAX_TIME_OFFSET of the footprint time."""

    @staticmethod
    def _granules(tmp_path):
        granules = {}
        for hour in range(6):
            start = _T0 + np.timedelta64(hour, "h")
            end = start + np.timedelta64(59, "m")
            times = start + np.arange(4) * np.timedelta64(10, "m")
            points = PointSamples(
                lats=np.full(4, 10.5),
                lons=np.full(4, 20.5),
                values=np.full((1, 4), float(hour), dtype=np.float32),
                times=times,
            )
            path = tmp_path / f"granule_{hour:02d}.nc"
            path.touch()
            granules[path] = (start, end, points)
        return granules

    def test_only_granules_in_the_window_are_loaded(self, tmp_path):
        """``PassReader.samples_in`` loads only the granules within ``MAX_TIME_OFFSET`` of a footprint, each once.

        A CLDPIX day is too large to hold at once, so a reader that loaded every staged granule would run out of memory,
        and one that reloaded a granule per footprint would multiply the run time; one that kept stale granules would
        grow without bound across a day.

        Builds six hourly granules whose values are their hour index, queries at hour 0 + 5 min and asserts granules
        0..3 are loaded and the nearest pass serves hour 0's values; then queries at hour 5 + 5 min and asserts 4 and 5
        are loaded once each, 0 and 1 are released, 2 and 3 are not reloaded, and hour 5's values are served.
        """
        reader = _GranuleReader(self._granules(tmp_path))
        box = BoundingBox(10.0, 11.0, 20.0, 21.0)
        # Footprint at hour 0 + 5 min: granules 0..3 lie within +-3 h; 4 and 5 do not.
        samples = reader.samples_in(box, _T0 + np.timedelta64(5, "m"))
        assert sorted(p.name for p in reader.loads) == [f"granule_0{h}.nc" for h in range(4)]
        assert set(samples.values[0].tolist()) == {0.0}  # the nearest pass is hour 0's
        # Moving to hour 5 loads 4 and 5, releases 0 and 1, and never reloads 2 and 3.
        samples = reader.samples_in(box, _T0 + np.timedelta64(5, "h") + np.timedelta64(5, "m"))
        assert sorted(p.name for p in reader.loads) == [f"granule_0{h}.nc" for h in range(6)]
        assert sorted(p.name for p in reader._loaded) == [f"granule_0{h}.nc" for h in range(2, 6)]
        assert set(samples.values[0].tolist()) == {5.0}

    def test_no_granule_in_window_gives_no_samples(self, tmp_path):
        """``PassReader.samples_in`` serves nothing and loads nothing when no granule is within ``MAX_TIME_OFFSET``.

        A footprint far from every staged granule has no coincident pass, so it must get no ancillary value rather than
        one from a pass hours away, and the reader should not open granules it cannot use.

        Queries the six hourly granules at hour 20, beyond the 3 h offset of the last one, and asserts zero samples are
        served and no granule is loaded.
        """
        reader = _GranuleReader(self._granules(tmp_path))
        samples = reader.samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), _T0 + np.timedelta64(20, "h"))
        assert samples.n_samples == 0
        assert reader.loads == []

    def test_invalid_span_raises(self, tmp_path):
        """``PassReader.samples_in`` raises ``ValueError`` when a granule reports an end time before its start.

        A reversed span would make the window test silently skip or misplace that granule, so footprints near it would
        lose their pass without any failure being reported.

        Swaps the start and end of the first granule's span and asserts the first query raises ``ValueError`` matching
        "invalid time span".
        """
        granules = self._granules(tmp_path)
        path = next(iter(granules))
        start, end, points = granules[path]
        granules[path] = (end, start, points)
        with pytest.raises(ValueError, match="invalid time span"):
            _GranuleReader(granules).samples_in(BoundingBox(10.0, 11.0, 20.0, 21.0), _T0)


class TestResolutionOfServedSamples:
    def test_declared_resolution_by_default(self):
        """Served samples carry the reader's declared ``RESOLUTION_KM`` when the native data measures no spacing.

        The weigher sizes its coverage measure from the resolution each sample set reports, so it must be
        the reader's own cell size.

        A query on the 111 km test grid reports 111 km.
        """
        reader = _GridReader([UNREAD_GRANULE])
        samples = reader.samples_in(BoundingBox(0.0, 1.0, 10.0, 11.0), _T0)
        assert samples.resolution_km == 111.0

    def test_measured_spacing_wins_over_the_declared_resolution(self):
        """A spacing measured on the loaded point cloud overrides ``RESOLUTION_KM`` for the served samples and padding.

        A source subsampled on delivery stands for larger cells than the instrument's nominal one, and must be
        credited with the cell it really covers.

        A 1 km point reader loads points measured at 7.2 km spacing; the served set reports 7.2 km, and a box
        0.02 degree from a point still serves it, which only the wider 7.2 km padding reaches.
        """
        points = PointSamples(
            lats=np.array([0.5, 0.5]), lons=np.array([10.5, 10.6]), values=np.array([[1.0, 2.0]]), spacing_km=7.2
        )
        samples = _HeldReader(points).samples_in(BoundingBox(0.0, 1.0, 10.0, 11.0), _T0)
        assert samples.resolution_km == 7.2
        # The query padding follows the measured spacing too: 7.2 km is 0.032 deg.
        assert _HeldReader(points).samples_in(BoundingBox(0.0, 1.0, 10.62, 10.63), _T0).n_samples == 1
