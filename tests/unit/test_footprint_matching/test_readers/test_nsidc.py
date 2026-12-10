"""Unit tests for NISEReader.

The tests write small NISE HDF-EOS4 granules with pyhdf (both hemispheres, the
duplicate ``Extent``/``Age`` SDS names and the hemisphere dimension names of a real
granule) and read them back on a coarse 4 x 4 EASE-Grid, so the hemisphere
selection, the pyproj EPSG:3408/3409 -> EPSG:4326 reprojection and the code-to-layer
split all run for real. ``TestNISEReaderRealSubset`` runs the reader on a real NISE_A2
granule.

Real NISE files can be downloaded from:
    NSIDC HTTPS: https://n5eil01u.ecs.nsidc.org/NISE/
    Earthdata login required: https://urs.earthdata.nasa.gov/
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from libera_utils.footprint_matching.readers._eos_metadata import ecs_range_span
from libera_utils.footprint_matching.readers.nsidc import (
    _HEMISPHERE_LABEL_NORTH,
    _HEMISPHERE_LABEL_SOUTH,
    NISEReader,
    _HemisphereGrid,
)
from libera_utils.footprint_matching.types import BoundingBox, SampleSet
from tests.plugins.footprint_matching_fixtures import UNREAD_GRANULE

_T = np.datetime64("2026-01-01T00:00:00", "ns")

# Expected output variables, in the canonical order the reader stacks them
# (axis 0 of the returned data array). Kept here so the tests assert the
# ordering contract independently of the reader's internal constants.
_EXPECTED_VARIABLES = (
    "Sea_Ice_Concentration",
    "Snow_Free_Land",
)


def _layer_index(name: str) -> int:
    """Return the axis-0 index of variable ``name`` in the reader output."""
    return _EXPECTED_VARIABLES.index(name)


# A coarse 4 x 4 EASE-Grid: 500 km cells give it a usable extent around each pole.
_TEST_ROWS = 4
_TEST_COLS = 4
_TEST_RESOLUTION_M = 500_000.0
_TEST_X_ORIGIN = -1_000_000.0  # meters
_TEST_Y_ORIGIN = 1_000_000.0  # meters


def _small_hemi(epsg: int, label: str) -> _HemisphereGrid:
    """A ``_HemisphereGrid`` on the coarse 4 x 4 test grid."""
    return _HemisphereGrid(
        epsg=epsg,
        hemisphere_label=label,
        grid_rows=_TEST_ROWS,
        grid_cols=_TEST_COLS,
        resolution_m=_TEST_RESOLUTION_M,
        x_origin=_TEST_X_ORIGIN,
        y_origin=_TEST_Y_ORIGIN,
    )


_TEST_HEMI_NORTH = _small_hemi(3408, _HEMISPHERE_LABEL_NORTH)
_TEST_HEMI_SOUTH = _small_hemi(3409, _HEMISPHERE_LABEL_SOUTH)
# The test grid's corners, as its granule's StructMetadata.0 states them.
_TEST_UPPER_LEFT_M = (_TEST_X_ORIGIN, _TEST_Y_ORIGIN)
_TEST_LOWER_RIGHT_M = (
    _TEST_X_ORIGIN + _TEST_COLS * _TEST_RESOLUTION_M,
    _TEST_Y_ORIGIN - _TEST_ROWS * _TEST_RESOLUTION_M,
)


def _filled(code: int) -> np.ndarray:
    return np.full((_TEST_ROWS, _TEST_COLS), code, dtype=np.uint8)


@pytest.fixture
def nise_granule_factory(nise_file_factory) -> Callable[..., Path]:
    """Factory writing a 4 x 4 NISE granule on the test grid; a hemisphere not given is all ocean (255).

    Keywords other than ``north`` and ``south`` pass to ``nise_file_factory``, overriding its ``StructMetadata.0``
    corners and the file name.
    """

    def _write(north: np.ndarray | None = None, south: np.ndarray | None = None, **metadata) -> Path:
        defaults = {
            "upper_left_m": _TEST_UPPER_LEFT_M,
            "lower_right_m": _TEST_LOWER_RIGHT_M,
            "filename": "NISE_AMSR2_20260101.HDFEOS",
        }
        return nise_file_factory(
            north=_filled(255) if north is None else north,
            south=_filled(255) if south is None else south,
            **{**defaults, **metadata},
        )

    return _write


@pytest.fixture
def north_test_grid(monkeypatch):
    """Read only the coarse 4 x 4 Northern test grid in place of the two 721 x 721 EASE-Grids."""
    monkeypatch.setattr(NISEReader, "_HEMISPHERES", (_TEST_HEMI_NORTH,))


@pytest.fixture
def nise_reader_factory(nise_granule_factory) -> Callable[..., NISEReader]:
    """Factory building a NISEReader over a written 4 x 4 granule (use with ``north_test_grid``)."""

    def _make(north: np.ndarray | None = None) -> NISEReader:
        return NISEReader([nise_granule_factory(north=north)])

    return _make


def _whole_grid_box(reader: NISEReader) -> BoundingBox:
    lats_2d, lons_2d = reader._compute_latlon_grid(reader._HEMISPHERES[0])
    return BoundingBox(
        float(lats_2d.min()) - 0.1,
        float(lats_2d.max()) + 0.1,
        float(lons_2d.min()) - 0.1,
        float(lons_2d.max()) + 0.1,
    )


class TestNISEReaderLatLonGrid:
    @pytest.mark.parametrize(
        ("hemi", "sign"),
        [pytest.param(_TEST_HEMI_NORTH, 1.0, id="north"), pytest.param(_TEST_HEMI_SOUTH, -1.0, id="south")],
    )
    def test_grid_reprojects_into_its_hemisphere(self, hemi, sign):
        """``_compute_latlon_grid`` returns one in-range latitude and longitude per pixel, in the grid's own hemisphere.

        The reader serves every pixel at its own reprojected center, so a misshapen or out-of-range coordinate array
        would misplace the data; and each hemisphere is reprojected with its own CRS (EPSG:3408 north, 3409 south), so
        the wrong one would place Arctic data over Antarctica or the reverse.

        Parametrized over the coarse 4 x 4 Northern and Southern test grids, which lie near their poles; each is
        reprojected and both arrays must have shape ``(4, 4)``, longitudes in [-180, 180], and every latitude on the
        grid's side of the equator, within [-90, 90].
        """
        lats_2d, lons_2d = NISEReader([UNREAD_GRANULE])._compute_latlon_grid(hemi)
        assert lats_2d.shape == lons_2d.shape == (_TEST_ROWS, _TEST_COLS)
        assert np.all((sign * lats_2d > 0) & (np.abs(lats_2d) <= 90))
        assert np.all((lons_2d >= -180) & (lons_2d <= 180))

    @pytest.mark.parametrize("hemi", NISEReader._HEMISPHERES, ids=lambda h: h.hemisphere_label)
    def test_full_grid_has_twelve_non_finite_corner_pixels(self, hemi):
        """On the full 721 x 721 grid, exactly 12 corner pixels reproject to non-finite coordinates.

        Pixels with a non-finite coordinate are dropped by the reader base class's point index; this pins how many there
        are, so a change to the grid geometry (origin, cell size or half-cell offset) that moved pixels into or out of
        the projection domain is caught.

        The parameters run each default hemisphere grid; the test counts non-finite latitudes and checks that latitude
        and longitude are non-finite at the same pixels.
        """
        # Of the 721 x 721 EASE-Grid, only 12 corner pixels lie outside the projection's domain.
        lats_2d, lons_2d = NISEReader([UNREAD_GRANULE])._compute_latlon_grid(hemi)
        assert (~np.isfinite(lats_2d)).sum() == 12
        assert np.array_equal(np.isfinite(lats_2d), np.isfinite(lons_2d))


@pytest.mark.usefixtures("north_test_grid")
class TestNISEReaderSamples:
    def test_returns_value_rows_and_1d_coords(self, nise_reader_factory):
        """``NISEReader.samples_in`` returns a ``SampleSet`` of float32 value rows per variable and 1-D coordinates.

        Downstream weighting expects this layout: a ``(2, n_pixels)`` value array matched to flat per-pixel coordinates,
        tagged with the reader's key and no timestamp source, as for any surface product.

        A 4 x 4 Northern grid of code 50 is queried over its whole extent, and the result's type, ``source``,
        ``timestamp_source``, value dtype and shape, and coordinate shapes are checked.
        """
        reader = nise_reader_factory(north=_filled(50))
        samples = reader.samples_in(_whole_grid_box(reader), _T)
        assert isinstance(samples, SampleSet)
        assert samples.source == "NISE"
        assert samples.timestamp_source is None
        assert samples.values.dtype == np.float32
        assert samples.values.shape == (len(NISEReader.VARIABLES), _TEST_ROWS * _TEST_COLS)
        assert samples.lats.shape == samples.lons.shape == (_TEST_ROWS * _TEST_COLS,)


class TestNISEExtentToCategoryMasks:
    # Every Extent code group (the granule's data_grid_key, reproduced in the nsidc module docstring), in one row.
    _CODES = (0, 1, 50, 100, 101, 102, 103, 104, 105, 251, 252, 253, 255)
    # One row per layer (sea ice concentration, snow-free land), one column per code.
    _EXPECTED = np.array(
        [
            [0.0, 0.01, 0.5, 1.0, 0.0, np.nan, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, np.nan, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, 0.0],
        ]
    )

    def test_each_code_sets_exactly_its_layers(self):
        """``_extent_to_category_masks`` splits every Extent code group into its two float32 layers and nothing else.

        Codes 1-100 are percent sea ice concentration, scaled to a fraction, and code 0 sets the snow-free land 0/1
        indicator; permanent ice (101), snow on land (103/104) and ocean (255) are valid 0.0 samples in both layers, so
        they count toward a footprint's coverage and lower both fractions; and the unused codes 102 and 105-251 and the
        252/253 quality flags are NaN in both layers, so the weigher counts them as missing rather than pulling every
        class fraction toward zero. A code routed to the wrong layer would misreport the surface under every footprint
        containing it.

        Splits one row holding a code from each group, including both ends of the concentration and unused ranges, and
        compares the float32 ``(2, 1, 13)`` stack with the expected table, NaN for NaN.
        """
        masks = NISEReader([UNREAD_GRANULE])._extent_to_category_masks(np.array([self._CODES], dtype=np.uint8))
        assert masks.dtype == np.float32
        assert masks.shape == (len(_EXPECTED_VARIABLES), 1, len(self._CODES))
        np.testing.assert_allclose(masks[:, 0, :], self._EXPECTED, rtol=0, atol=1e-6, equal_nan=True)


class TestNISEReadExtentSds:
    """Hemisphere selection on a written granule whose two grids share SDS names."""

    def test_each_label_returns_its_own_grid(self, nise_granule_factory):
        """``_read_sds`` returns the ``Extent`` SDS of the hemisphere whose label it is given.

        Both hemispheres name their field ``Extent``, so selecting by name always returns the Northern grid; the
        Southern data would then be silently replaced by the Northern.

        A granule with different codes in each hemisphere is written, and each label must return that hemisphere's
        array.
        """
        north, south = _filled(50), _filled(101)
        path = nise_granule_factory(north=north, south=south)
        np.testing.assert_array_equal(NISEReader._read_sds(path, "Extent", _HEMISPHERE_LABEL_NORTH), north)
        np.testing.assert_array_equal(NISEReader._read_sds(path, "Extent", _HEMISPHERE_LABEL_SOUTH), south)

    def test_unknown_label_raises(self, nise_granule_factory):
        """``_read_sds`` raises ``KeyError`` when no ``Extent`` SDS matches the hemisphere label.

        A staged file without the expected grid must stop the run with a message saying what file to stage, rather than
        serving no data or another hemisphere's data.

        A valid granule is read with the label ``"Equatorial"``, and the error message is checked for its staging
        advice.
        """
        with pytest.raises(KeyError, match="NISE or NISE_A2 HDF-EOS granule"):
            NISEReader._read_sds(nise_granule_factory(), "Extent", "Equatorial")

    def test_extent_not_matching_the_grid_raises(self, nise_granule_factory):
        """``NISEReader._load_granule`` raises ``ValueError`` when an ``Extent`` SDS is not its grid's declared shape.

        Pixel coordinates are computed from the declared grid, so an SDS of another shape cannot be geolocated and would
        otherwise misplace every pixel or fail obscurely.

        A 4 x 4 granule is read with the reader's 721 x 721 grids, and the error message must name both shapes.
        """
        path = nise_granule_factory()
        with pytest.raises(ValueError, match=r"Extent SDS has shape \(4, 4\).*721 x 721"):
            NISEReader([path])._load_granule(path)

    @pytest.mark.usefixtures("north_test_grid")
    def test_age_not_matching_the_grid_raises(self, nise_granule_factory):
        """``NISEReader._load_granule`` raises ``ValueError`` when an ``Age`` SDS is not its grid's declared shape.

        Each pixel is dated from the ``Age`` at its own row and column, so an ``Age`` of another shape would date pixels
        from the wrong cells, or fail obscurely.

        A 4 x 4 granule on the 4 x 4 test grid is written with a 3 x 3 Northern ``Age``, and the error must name its
        shape.
        """
        path = nise_granule_factory(north=_filled(50), north_age=np.zeros((3, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match=r"Age SDS has shape \(3, 3\)"):
            NISEReader([path])._load_granule(path)


@pytest.mark.usefixtures("north_test_grid")
class TestNISEGridGeometry:
    """Each hemisphere's ``StructMetadata.0`` grid is checked against the grid it is geolocated on."""

    @pytest.mark.parametrize(
        "metadata",
        [
            pytest.param({"upper_left_m": (-1_100_000.0, 1_000_000.0)}, id="upper-left"),
            pytest.param({"lower_right_m": (1_000_000.0, -1_050_000.0)}, id="lower-right"),
        ],
    )
    def test_other_corners_raise(self, metadata, nise_granule_factory):
        """``NISEReader._load_granule`` raises ``ValueError`` when ``StructMetadata.0`` gives other grid corners.

        Pixel centers are computed from the reader's fixed grid, so a granule of the same shape on another extent would
        be geolocated wrongly with no error.

        The parameters move the upper-left or the lower-right corner of an otherwise matching 4 x 4 granule; the load
        must raise a message naming the grid, both sets of corners and what to stage.
        """
        path = nise_granule_factory(**metadata)
        with pytest.raises(ValueError, match=r"grid 'Northern Hemisphere' YDim=4, XDim=4, corners .*stage the 25 km"):
            NISEReader([path])._load_granule(path)

    def test_other_projection_raises(self, nise_granule_factory):
        """``NISEReader._load_granule`` raises ``ValueError`` when a grid names a projection other than ``GCTP_LAMAZ``.

        The pixel centers are reprojected from the EASE-Grid's Lambert azimuthal equal-area CRS, which is wrong for a
        grid in any other projection.

        A granule whose grids name ``GCTP_GEO`` is loaded, and the error must name both projections.
        """
        path = nise_granule_factory(projection="GCTP_GEO")
        with pytest.raises(ValueError, match="Projection=GCTP_GEO .* not the EASE-Grid GCTP_LAMAZ"):
            NISEReader([path])._load_granule(path)

    def test_missing_struct_metadata_raises(self, nise_granule_factory):
        """``NISEReader._load_granule`` raises ``ValueError`` when the granule has no ``StructMetadata.0`` grid.

        Without the attribute the reader cannot confirm the grid it geolocates on, and a distributed NISE granule always
        carries it.

        A granule written without ``StructMetadata.0`` is loaded, and the error must name the missing grid.
        """
        path = nise_granule_factory(struct_metadata=False)
        with pytest.raises(ValueError, match="has no grid named 'Northern Hemisphere'"):
            NISEReader([path])._load_granule(path)


class TestNISEReaderBothHemispheres:
    """The reader reads and merges both the Northern and Southern EASE-Grids."""

    def test_both_hemispheres_are_concatenated(self, monkeypatch, nise_granule_factory):
        """``NISEReader._load_granule`` merges both hemispheres' pixels into one point cloud.

        Footprints over either pole draw from the same cloud, so a hemisphere left out of the merge would leave its
        footprints without data.

        A granule with code 50 in both 4 x 4 grids is loaded; the cloud must hold latitudes on both sides of the
        equator, 64 points (32 pixels at two crossings each) and a ``(2, 64)`` value array.
        """
        monkeypatch.setattr(NISEReader, "_HEMISPHERES", (_TEST_HEMI_NORTH, _TEST_HEMI_SOUTH))
        path = nise_granule_factory(north=_filled(50), south=_filled(50))
        points = NISEReader([path])._load_granule(path)
        # The point cloud spans both hemispheres and keeps every pixel (no code 254 to drop), each at both crossings.
        assert np.any(points.lats > 0)
        assert np.any(points.lats < 0)
        expected = 2 * 2 * _TEST_ROWS * _TEST_COLS
        assert points.lats.size == points.lons.size == expected
        assert points.values.shape == (len(NISEReader.VARIABLES), expected)

    def test_southern_box_is_served_from_the_southern_grid(self, monkeypatch, nise_granule_factory):
        """A box over the Southern grid is served the Southern hemisphere's values, not the Northern's.

        This guards the end-to-end path for the hemisphere that name-based SDS selection would miss: a Southern
        footprint must see Antarctic data.

        A granule with open ocean in the North and code 50 in the South is read with only the Southern grid and queried
        over that grid; all 16 pixels must come back with 0.5 sea ice concentration.
        """
        monkeypatch.setattr(NISEReader, "_HEMISPHERES", (_TEST_HEMI_SOUTH,))
        reader = NISEReader([nise_granule_factory(north=_filled(255), south=_filled(50))])
        values = reader.samples_in(_whole_grid_box(reader), _T).values
        assert values.shape[1] == _TEST_ROWS * _TEST_COLS
        assert np.allclose(values[_layer_index("Sea_Ice_Concentration")], 0.5, atol=1e-5)

    @pytest.mark.usefixtures("north_test_grid")
    def test_off_earth_code_254_is_dropped_not_zeroed(self, nise_reader_factory):
        """``NISEReader._load_granule`` removes pixels with Extent code 254 from the point cloud.

        Code 254 marks off-Earth grid corners that reproject into the opposite hemisphere; kept as all-zero layers they
        would dilute the class fractions of that hemisphere's footprints.

        Two corners of a 4 x 4 Northern grid of code 50 are set to 254, and the loaded cloud must hold the other 14
        pixels, each at two crossings.
        """
        # Off-Earth corner pixels (254) are removed from the point cloud entirely, not
        # carried as all-zero layers (which would dilute the opposite hemisphere).
        raw = _filled(50)
        raw[0, 0] = 254
        raw[-1, -1] = 254
        reader = nise_reader_factory(north=raw)
        points = reader._load_granule(reader.file_paths[0])
        expected = 2 * (_TEST_ROWS * _TEST_COLS - 2)
        assert points.lats.size == points.lons.size == expected
        assert points.values.shape == (len(NISEReader.VARIABLES), expected)


def _crossing(day: str, lon: float, local_solar_hours: float) -> np.datetime64:
    """The UTC instant on ``day`` at which longitude ``lon`` reaches ``local_solar_hours`` local solar time."""
    hours = (local_solar_hours - lon / 15.0) % 24.0
    return np.datetime64(day, "ns") + np.timedelta64(round(hours * 3600e9), "ns")


@pytest.mark.usefixtures("north_test_grid")
class TestNISEObservationTime:
    """Each pixel is dated from its Age and timed at the GCOM-W crossings: a sea ice, permanent ice or ocean
    pixel at both, and each location serves its nearest one; a snow-extent pixel at the descending crossing only."""

    # Pixel (1, 1) of the coarse Northern test grid, and its longitude there.
    _ROW, _COL = 1, 1

    @pytest.fixture
    def pixel_lon(self):
        _, lons_2d = NISEReader([UNREAD_GRANULE])._compute_latlon_grid(_TEST_HEMI_NORTH)
        return float(lons_2d[self._ROW, self._COL])

    @pytest.fixture
    def pixel_lat(self):
        lats_2d, _ = NISEReader([UNREAD_GRANULE])._compute_latlon_grid(_TEST_HEMI_NORTH)
        return float(lats_2d[self._ROW, self._COL])

    @pytest.fixture
    def pixel_box(self):
        lats_2d, lons_2d = NISEReader([UNREAD_GRANULE])._compute_latlon_grid(_TEST_HEMI_NORTH)
        lat, lon = lats_2d[self._ROW, self._COL], lons_2d[self._ROW, self._COL]
        return BoundingBox(float(lat) - 0.01, float(lat) + 0.01, float(lon) - 0.01, float(lon) + 0.01)

    @pytest.fixture
    def granule(self, nise_granule_factory):
        """Factory writing one 4 x 4 Northern granule for ``day`` with every pixel at ``code`` and ``age``."""

        def _write(day, code, age=1):
            return nise_granule_factory(
                north=_filled(code),
                north_age=_filled(age),
                day=day,
                filename=f"NISE_AMSR2_{day.replace('-', '')}.HDFEOS",
            )

        return _write

    @staticmethod
    def _pixel_times(points, pixel_lat, pixel_lon):
        at_pixel = np.isclose(points.lats, pixel_lat) & np.isclose(points.lons, pixel_lon)
        return np.sort(points.times[at_pixel])

    @pytest.mark.parametrize("code", [50, 101], ids=["sea-ice", "permanent-ice"])
    def test_a_pixel_is_dated_by_its_age_at_both_crossings(self, granule, pixel_lat, pixel_lon, code):
        """A pixel with Age 2 in the granule of 2026-01-03 is timed on 2026-01-01, at its 13:30 and 01:30 crossings.

        NISE carries a pixel's last observation forward, so the file's date is not when the pixel was seen; serving it
        at the file's date would pair a footprint with an observation days older than it looks. NISE does not say which
        AMSR2 pass saw the pixel, so both crossings of its longitude that day are candidates.

        Runs a sea ice and a permanent ice pixel, so permanent ice keeps a valid Age (only a fill Age is replaced).
        Loads a granule of 2026-01-03 whose pixels have Age 2 and asserts the pixel's two times are its ascending and
        descending crossings on 2026-01-01.
        """
        path = granule("2026-01-03", code=code, age=2)
        times = self._pixel_times(NISEReader([path])._load_granule(path), pixel_lat, pixel_lon)
        expected = sorted([_crossing("2026-01-01", pixel_lon, 13.5), _crossing("2026-01-01", pixel_lon, 1.5)])
        np.testing.assert_array_equal(times, expected)

    @pytest.mark.parametrize(
        ("day", "hours", "expected"),
        [
            pytest.param("2026-01-03", 1.5, 0.30, id="late-D-takes-D+1-descending"),
            pytest.param("2026-01-02", 13.5, 0.20, id="D-ascending-takes-D"),
            pytest.param("2026-01-01", 13.5, 0.10, id="D-1-ascending-takes-D-1"),
        ],
    )
    def test_each_location_takes_its_nearest_observation_across_days(
        self, granule, pixel_lon, pixel_box, day, hours, expected
    ):
        """At a footprint's location, the observation nearest the footprint time is served, whichever day holds it.

        A footprint near midnight can be hours from the next day's pass over its location and most of a day from its
        own day's; serving its own day's would pair it with the farther observation.

        Stages the files dated D, D+1 and D+2 with 10, 20 and 30 % sea ice, whose Age-1 pixels were observed on D-1, D
        and D+1, queries the pixel 20 minutes before one of its crossings, and asserts only that crossing's day's
        concentration is served.
        """
        paths = [granule(d, code=c) for d, c in (("2026-01-02", 10), ("2026-01-03", 20), ("2026-01-04", 30))]
        time = _crossing(day, pixel_lon, hours) - np.timedelta64(20, "m")
        samples = NISEReader(paths).samples_in(pixel_box, time)
        np.testing.assert_allclose(samples.values[_layer_index("Sea_Ice_Concentration")], [expected], atol=1e-6)

    def test_a_box_with_mixed_ages_keeps_every_pixel(self, nise_granule_factory, monkeypatch):
        """Pixels last observed on different days are all served, each at its own nearest time.

        A footprint is served every location's nearest observation within ``MAX_TIME_OFFSET``: dropping a neighbour
        observed on another day would lower the footprint's coverage though NISE has a value there.

        Writes one granule whose pixels alternate Age 1 and Age 5, queries the whole grid, and asserts all 16 pixels are
        served once each.
        """
        ages = np.tile(np.array([1, 5], dtype=np.uint8), (_TEST_ROWS, _TEST_COLS // 2))
        reader = NISEReader([nise_granule_factory(north=_filled(50), north_age=ages)])
        samples = reader.samples_in(_whole_grid_box(reader), _T)
        assert samples.n_samples == _TEST_ROWS * _TEST_COLS

    def test_an_observation_repeated_in_two_files_is_served_once(self, granule):
        """A pixel carried from one file to the next with the same observation is served once, not once per file.

        An aged pixel is the same observation in every later file (Age 1 on D, Age 2 on D+1); the footprint mean weights
        each sample, so serving both copies would give that pixel double weight against a pixel seen in one file.

        Stages D with Age 1 and D+1 with Age 2, both at 40 % sea ice, queries the whole grid and asserts 16 samples.
        """
        paths = [granule("2026-01-02", code=40, age=1), granule("2026-01-03", code=40, age=2)]
        reader = NISEReader(paths)
        samples = reader.samples_in(_whole_grid_box(reader), np.datetime64("2026-01-01T12:00", "ns"))
        assert samples.n_samples == _TEST_ROWS * _TEST_COLS

    def test_a_pixel_with_no_surface_class_does_not_displace_another_days(self, granule, pixel_lon, pixel_box):
        """A no-class pixel (here 253, suspect ice) observed on D+1 does not displace D's valid concentration.

        A pixel that belongs to no surface class is not an observation of the surface: kept, it could be the sample
        nearest a footprint near midnight and leave the footprint with no value though D has one.

        Stages the file dated D+1 at 30 % sea ice, whose Age-1 pixels were observed on D, and the file dated D+2 at code
        253, queries 20 minutes before D+1's descending crossing, and asserts D's 0.30 is served.
        """
        paths = [granule("2026-01-03", code=30), granule("2026-01-04", code=253)]
        time = _crossing("2026-01-03", pixel_lon, 1.5) - np.timedelta64(20, "m")
        samples = NISEReader(paths).samples_in(pixel_box, time)
        np.testing.assert_allclose(samples.values[_layer_index("Sea_Ice_Concentration")], [0.30], atol=1e-6)

    @pytest.mark.parametrize("code", [0, 50, 255], ids=["snow-free-land", "sea-ice", "ocean"])
    def test_a_pixel_with_age_fill_is_not_served(self, granule, pixel_lat, pixel_lon, code):
        """A pixel whose Age is fill (255) is not loaded, of every class but permanent ice.

        NSIDC gives Age 255 as the fill value for off-Earth and undetermined data pixels, so its observation day is
        unknown; dated on the file's date it would be served as a new observation.

        Each case loads a granule of 2026-01-03 whose pixels are all snow-free land, 50 % sea ice or ocean, with Age
        255, and asserts the loaded points hold no time at the test pixel's location.
        """
        path = granule("2026-01-03", code=code, age=255)
        assert self._pixel_times(NISEReader([path])._load_granule(path), pixel_lat, pixel_lon).size == 0

    def test_a_snow_extent_pixel_is_timed_at_the_descending_crossing_only(self, granule, pixel_lat, pixel_lon):
        """A snow-free land pixel carries only its 01:30 descending crossing.

        NISE grids snow extent from the morning (descending) passes alone, so the afternoon crossing never fed the
        value; offered as a candidate, it could pair a footprint with a pass that did not observe the pixel.

        Loads a granule of 2026-01-03 of snow-free land (code 0) with Age 1 and asserts the test pixel has one time,
        its 01:30 crossing on 2026-01-02.
        """
        path = granule("2026-01-03", code=0)
        times = self._pixel_times(NISEReader([path])._load_granule(path), pixel_lat, pixel_lon)
        np.testing.assert_array_equal(times, [_crossing("2026-01-02", pixel_lon, 1.5)])

    def test_permanent_ice_with_age_fill_is_dated_a_day_before_the_file(self, granule, pixel_lat, pixel_lon):
        """A permanent ice pixel (101) whose Age is fill is served at both crossings a day before the file's date.

        A distributed granule gives the permanent ice nearest the South Pole a fill Age; dropped, every footprint there
        would score no NISE coverage though its surface class is known and does not change from day to day.

        Loads a granule of 2026-01-03 of code 101 with Age 255 and asserts the pixel's times are its two crossings on
        2026-01-02 and its value is 0.0 in both layers.
        """
        path = granule("2026-01-03", code=101, age=255)
        points = NISEReader([path])._load_granule(path)
        at_pixel = np.isclose(points.lats, pixel_lat) & np.isclose(points.lons, pixel_lon)
        expected = sorted([_crossing("2026-01-02", pixel_lon, 13.5), _crossing("2026-01-02", pixel_lon, 1.5)])
        np.testing.assert_array_equal(np.sort(points.times[at_pixel]), expected)
        np.testing.assert_array_equal(points.values[:, at_pixel], 0.0)

    def test_permanent_ice_with_age_fill_is_served_once_across_staged_days(self, granule, pixel_lon, pixel_box):
        """Permanent ice with fill Age in every staged file is served at a location, not dropped.

        Each file's copy is dated a day before its own date, so the copies are a day apart like observed pixels and the
        nearest one is served.

        Stages files dated 2026-01-02, 01-03 and 01-04 of code 101 with Age 255, queries at the pixel's 2026-01-02
        ascending crossing, and asserts one sample of 0.0.
        """
        paths = [granule(d, code=101, age=255) for d in ("2026-01-02", "2026-01-03", "2026-01-04")]
        samples = NISEReader(paths).samples_in(pixel_box, _crossing("2026-01-02", pixel_lon, 13.5))
        assert samples.n_samples == 1
        np.testing.assert_array_equal(samples.values, 0.0)

    def test_a_pixel_older_than_a_week_is_not_served(self, granule, pixel_lon, pixel_box):
        """A pixel observed more than 7 days from the footprint time is not served.

        NISE carries an observation forward for up to 254 days; one more than a week old no longer describes the
        surface under the footprint, so its location scores no coverage rather than a stale value.

        Writes a snow-free land granule of 2026-01-10 with Age 8 (observed at the 2026-01-02 descending crossing) and
        asserts the pixel is served 1 minute inside 7 days of that crossing and not 1 minute beyond.
        """
        reader = NISEReader([granule("2026-01-10", code=0, age=8)])
        observed = _crossing("2026-01-02", pixel_lon, 1.5)
        week = np.timedelta64(7, "D")
        assert reader.samples_in(pixel_box, observed + week - np.timedelta64(1, "m")).n_samples == 1
        assert reader.samples_in(pixel_box, observed + week + np.timedelta64(1, "m")).n_samples == 0

    @pytest.mark.parametrize("time", ["2026-01-01T00:00:00", "2026-01-01T23:59:59"], ids=["start-of-D", "end-of-D"])
    def test_every_staged_day_stays_in_the_granule_window(self, granule, time):
        """The files dated D, D+1 and D+2 stay in the granule window for every footprint of day D.

        An aged pixel is timed before its file's span, so a file the window released early could hold the observation
        nearest a footprint.

        Stages the three daily files and asserts ``granules_in_window`` returns all three at the start and the end of
        day D.
        """
        paths = [granule(day, code=50) for day in ("2026-01-01", "2026-01-02", "2026-01-03")]
        assert NISEReader(paths).granules_in_window(np.datetime64(time, "ns")) == paths

    def test_a_footprint_late_on_d_takes_the_next_days_observation_from_the_file_dated_d_plus_2(self, granule):
        """A footprint at 23:30 UTC on D is served the observation of D+1, which only the file dated D+2 holds.

        A NISE file holds data from before its date, so the next day's pass over a location near midnight reaches the
        run only through the file dated two days after the footprints' day.

        Uses the grid's row 0, column 1 pixel, whose nearest crossing to 23:30 on D falls on D+1. Stages
        the files dated D, D+1 and D+2 at 10, 20 and 30 % sea ice with Age 1 (observed on D-1, D and D+1), checks that
        the pixel's nearest crossing to 23:30 on D is on D+1, and asserts 0.30 is served.
        """
        lats_2d, lons_2d = NISEReader([UNREAD_GRANULE])._compute_latlon_grid(_TEST_HEMI_NORTH)
        pixel_lat, pixel_lon = float(lats_2d[0, 1]), float(lons_2d[0, 1])
        pixel_box = BoundingBox(pixel_lat - 0.01, pixel_lat + 0.01, pixel_lon - 0.01, pixel_lon + 0.01)
        footprint = np.datetime64("2026-01-02T23:30", "ns")
        crossings = {
            day: [_crossing(day, pixel_lon, hours) for hours in (1.5, 13.5)] for day in ("2026-01-02", "2026-01-03")
        }
        nearest_day = min(crossings, key=lambda day: min(abs(t - footprint) for t in crossings[day]))
        assert nearest_day == "2026-01-03", "the test pixel's D+1 crossing must be the nearer one at 23:30 on D"
        paths = [granule(d, code=c) for d, c in (("2026-01-02", 10), ("2026-01-03", 20), ("2026-01-04", 30))]
        samples = NISEReader(paths).samples_in(pixel_box, footprint)
        np.testing.assert_allclose(samples.values[_layer_index("Sea_Ice_Concentration")], [0.30], atol=1e-6)

    def test_a_granule_without_age_raises(self, fmatch_real_data_path):
        """A granule with no ``Age`` SDS cannot be dated, so loading it raises ``KeyError`` naming the field.

        Without ``Age`` every pixel would have to be dated at the file's date, silently treating old observations as
        new; the checked-in real subset has no ``Age`` fields, so it stands in for such a file.

        Loads the checked-in subset itself, not the session copy that has an ``Age`` added, and asserts ``KeyError``
        whose message names the ``'Age'`` SDS (scientific data set, an array in an HDF4 file).
        """
        path = fmatch_real_data_path / "NISE_AMSR2_20260611_subset.HDFEOS"
        with pytest.raises(KeyError, match="'Age' SDS"):
            NISEReader([path])._load_granule(path)


class TestNISEReaderRealSubset:
    """A real NISE_A2 (AMSR-2) granule for 2026-06-11, with both full hemisphere grids.

    The reader fixes the 721 x 721 EASE-Grid geometry, so the grids are not cut; the
    subset has no ``Age`` fields, and the session copy read here has an ``Age`` of 1 added
    (``fmatch_real_ancillary_granules``). Northern ``Extent`` stays the first SDS and
    Southern the second, so the selection by dimension label runs as on the distributed
    file. Pinned values are the source granule's own.
    """

    _TIME = np.datetime64("2026-06-11T00:00:00", "ns")

    @pytest.fixture
    def reader(self, fmatch_real_ancillary_granules):
        return NISEReader([fmatch_real_ancillary_granules["NISE"]])

    def test_reads_both_extent_sds_by_hemisphere(self, reader):
        """On the real granule, ``_read_sds`` returns a different 721 x 721 Extent grid for each hemisphere label.

        This confirms hemisphere selection by dimension label works on the layout NSIDC distributes, not only on the
        written fixture.

        Both labels are read; the arrays must have the full grid shape and must differ.
        """
        path = reader.file_paths[0]
        north = NISEReader._read_sds(path, "Extent", _HEMISPHERE_LABEL_NORTH)
        south = NISEReader._read_sds(path, "Extent", _HEMISPHERE_LABEL_SOUTH)
        assert north.shape == south.shape == (721, 721)
        # Two genuinely different grids, not the same SDS resolved twice.
        assert not np.array_equal(north, south)

    def test_point_cloud_spans_both_hemispheres_without_corner_fill(self, reader):
        """On the real granule, ``NISEReader._load_granule`` yields both hemispheres less the off-Earth and no-class pixels.

        The point count pins the number of pixels dropped from the two full grids: the code 254 corners and the 41,823
        pixels that belong to no surface class. The latitude extent shows the Antarctic reaches the South Pole and the
        Arctic stops at the AMSR-2 pole hole (code 253, suspect ice), whose pixels are not loaded.

        The real granule is loaded; the cloud must hold its 769,963 pixels at the descending crossing and the 579,762
        sea ice, permanent ice and ocean pixels among them again at the ascending crossing, with a minimum latitude
        below -89.9 and a maximum between 88.5 and 89.
        """
        points = reader._load_granule(reader.file_paths[0])
        # 2 x 721 x 721 pixels less the off-Earth corners (code 254) and the no-class pixels, at the descending
        # crossing, plus all but the 190,201 snow-free land and snow pixels at the ascending one.
        assert points.lats.size == 769963 + (769963 - 190201)
        assert 88.5 < points.lats.max() < 89.0
        assert points.lats.min() < -89.9

    @pytest.mark.parametrize("hemi", NISEReader._HEMISPHERES, ids=lambda h: h.hemisphere_label)
    def test_every_non_finite_pixel_is_off_earth(self, reader, hemi):
        """On the real granule, every pixel that reprojects to a non-finite coordinate carries code 254.

        The reader drops corner pixels by their code, so this confirms that the code-based drop also covers the pixels
        the projection cannot place.

        The parameters run each default hemisphere grid; the Extent codes at the non-finite latitudes must all be 254.
        """
        # The reader drops off-Earth pixels by their code, which covers every non-finite one.
        raw = NISEReader._read_sds(reader.file_paths[0], "Extent", hemi.hemisphere_label)
        lats_2d, _ = reader._compute_latlon_grid(hemi)
        assert np.all(raw[~np.isfinite(lats_2d)] == 254)

    def test_surface_classes_at_known_places(self, reader):
        """On the real granule, queries at three known places return the expected surface classes.

        This ties the code-to-layer split and the reprojection together on real data: a wrong mapping or misplaced grid
        would put the wrong class at a recognizable location.

        Boxes at the South Pole, 85 degrees north on the prime meridian and in central Kansas must return permanent ice
        (a valid sample of neither class), 0.96 sea ice concentration and snow-free land respectively; the expected values
        are the source granule's own.
        """
        layer = {name: _layer_index(name) for name in _EXPECTED_VARIABLES}
        south_pole = reader.samples_in(BoundingBox(-90.0, -89.5, -180.0, 180.0), self._TIME).values
        assert south_pole.size > 0
        assert np.all(south_pole == 0.0)
        arctic = reader.samples_in(BoundingBox(84.9, 85.1, -0.3, 0.3), self._TIME).values
        assert np.allclose(arctic[layer["Sea_Ice_Concentration"]], 0.96)
        kansas = reader.samples_in(BoundingBox(38.4, 38.6, -98.8, -98.2), self._TIME).values
        assert np.all(kansas[layer["Snow_Free_Land"]] == 1.0)

    def test_suspect_ice_at_the_north_pole_is_not_served(self, reader):
        """On the real granule, the North Pole pixels are not served at all.

        The AMSR-2 pole hole is coded 253 (suspect ice value), which belongs to no class: served as zeros it would report
        open conditions at the pole, and served as NaN it could be the sample nearest a footprint and displace another
        day's observation of the same location. Unserved, a footprint over it scores no coverage there.

        A box from 89.5 degrees north to the pole is queried, and it must return no samples.
        """
        north_pole = reader.samples_in(BoundingBox(89.5, 90.0, -180.0, 180.0), self._TIME)
        assert north_pole.n_samples == 0

    def test_granule_span_is_the_granule_date(self, fmatch_real_ancillary_granules):
        """``NISEReader.granule_span`` dates the real granule from the ``RANGEDATETIME`` group of its ``coremetadata.0``: the day ``20260611`` in its name.

        The FMATCH runner rejects a granule whose span lies more than a day from the input's footprint times, so a
        misread span would reject the right granule or accept one from the wrong day. Read without constructing the
        reader, as the runner reads it.
        """
        start, end = NISEReader.granule_span(fmatch_real_ancillary_granules["NISE"])
        assert start == np.datetime64("2026-06-11T00:00:00", "ns")
        assert end == np.datetime64("2026-06-12T00:00:00", "ns")


class TestNISEGranuleSpan:
    """``NISEReader.granule_span`` dates a granule from the ``RANGEDATETIME`` group of its ``coremetadata.0``."""

    def test_granule_without_a_date_raises(self, nise_file_factory):
        """``NISEReader.granule_span`` raises ``ValueError`` for a granule that does not record the day it covers.

        A run compares each granule's day with the footprint times to refuse a file from the wrong day, and the reader
        dates every pixel back from that day by its ``Age``. A file with no date cannot be checked or dated, and
        guessing its day could match footprints to snow and ice from another day, so the read stops and names the
        missing field.

        Writes a 2 x 2 granule of ocean without ``coremetadata.0``, the attribute that holds the date, and asserts the
        error names ``RANGEBEGINNINGDATE``.
        """
        path = nise_file_factory(
            north=np.full((2, 2), 255, dtype=np.uint8),
            south=np.full((2, 2), 255, dtype=np.uint8),
            day=None,
        )

        with pytest.raises(ValueError, match="RANGEBEGINNINGDATE"):
            NISEReader.granule_span(path)

    @pytest.mark.parametrize(
        ("values", "match"),
        [
            (("2026-06-12", "00:00:00", "2026-06-11", "00:00:00"), "ends"),
            (("2026-13-40", "00:00:00", "2026-06-11", "00:00:00"), "ISO 8601"),
        ],
    )
    def test_invalid_range_raises(self, values, match):
        """``ecs_range_span`` rejects a range that ends before it begins or is not a date."""
        with pytest.raises(ValueError, match=match):
            ecs_range_span(*values, source="NISE.HDFEOS")
