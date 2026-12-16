"""Tests for the L1A algorithm's checks on its manifest and its day's times, which refuse a run before it writes."""

from datetime import date, datetime

import numpy as np
import pytest
import xarray as xr

from libera_utils.constants import DataProductIdentifier, LiberaApid, ProcessingStepIdentifier
from libera_utils.io.manifest import ProcessingStepIdMismatchError
from libera_utils.l1a import l1a_algorithm
from libera_utils.l1a.l1a_algorithm import run_algorithm

DAY = datetime(2028, 2, 15)
NOM_HK = ProcessingStepIdentifier.l1a_nom_hk
FLIGHT_NOM_HK = "P1591057AAAAAAAAAAAAAT25255141303501.PDS"
FLIGHT_NOM_HK_CONSTRUCTION_RECORD = "P1591057AAAAAAAAAAAAAT25255141303500.PDS"
FLIGHT_SC_POS = "P1590011AAAAAAAAAAAAAT25255141303501.PDS"
GROUND_NOM_HK = "LIBERA_SDC_1057_ccsds_2025_318_12_00_00"


@pytest.fixture
def l0_file(tmp_path):
    """Factory creating an empty file under an L0 name; the checks read names only."""

    def _create(name):
        path = tmp_path / "l0" / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
        return path

    return _create


@pytest.fixture
def parse_not_reached(monkeypatch):
    """Fail the test if a run gets as far as parsing packets."""

    def _parse(*args, **kwargs):
        raise AssertionError("the run parsed packets, but should have been refused before")

    monkeypatch.setattr(l1a_algorithm, "parse_packets_to_l1a_dataset", _parse)


@pytest.fixture
def parse_reached(monkeypatch):
    """Stop a run with ``ParseReached`` when it gets as far as parsing packets."""

    class ParseReached(Exception):
        pass

    def _parse(*args, **kwargs):
        raise ParseReached()

    monkeypatch.setattr(l1a_algorithm, "parse_packets_to_l1a_dataset", _parse)
    return ParseReached


@pytest.mark.usefixtures("l1a_processing_path", "parse_not_reached")
class TestRefusals:
    """A manifest the algorithm cannot run is refused, naming what to fix, before any packet is parsed."""

    def test_missing_processing_step_id(self, l1a_input_manifest, l0_file):
        manifest = l1a_input_manifest(None, DAY, l0_file(FLIGHT_NOM_HK))
        with pytest.raises(ValueError, match=r'configuration\["processing_step_id"\]'):
            run_algorithm(manifest)

    @pytest.mark.parametrize("step", ["l1a-nope", "l1b-rad"])
    def test_unknown_or_non_l1a_processing_step_id(self, step, l1a_input_manifest, l0_file):
        manifest = l1a_input_manifest(step, DAY, l0_file(FLIGHT_NOM_HK))
        with pytest.raises(ValueError, match=rf"{step!r} is not a L1A processing step.*processing_step_id"):
            run_algorithm(manifest)

    def test_processing_step_id_disagreeing_with_the_argument(self, l1a_input_manifest, l0_file):
        manifest = l1a_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK))
        with pytest.raises(ProcessingStepIdMismatchError):
            run_algorithm(manifest, ProcessingStepIdentifier.l1a_sc_pos)

    def test_processing_path_not_set(self, l1a_input_manifest, l0_file, monkeypatch):
        monkeypatch.delenv("PROCESSING_PATH")
        manifest = l1a_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK))
        with pytest.raises(ValueError, match="PROCESSING_PATH environment variable is not set"):
            run_algorithm(manifest)

    def test_missing_start_time(self, l1a_input_manifest, l0_file):
        manifest = l1a_input_manifest(NOM_HK, None, l0_file(FLIGHT_NOM_HK))
        with pytest.raises(ValueError, match=r'configuration\["start_time"\] is None'):
            run_algorithm(manifest)

    def test_malformed_start_time(self, l1a_input_manifest, l0_file):
        manifest = l1a_input_manifest(NOM_HK, None, l0_file(FLIGHT_NOM_HK), configuration={"start_time": "2028-02-15"})
        with pytest.raises(ValueError, match=r'configuration\["start_time"\] is \'2028-02-15\''):
            run_algorithm(manifest)

    def test_no_files(self, l1a_input_manifest):
        manifest = l1a_input_manifest(NOM_HK, DAY)
        with pytest.raises(ValueError, match="lists no file"):
            run_algorithm(manifest)

    @pytest.mark.parametrize(
        ("name", "message"),
        [
            pytest.param(
                "notes.txt", "is not named as an L0 PDS file or a ground-test capture; see File Naming", id="not-l0"
            ),
            pytest.param(
                "LIBERA_SDC_1057_ccsds_2025_318_13_16_34",
                "is not named as an L0 PDS file or a ground-test capture: Bin start",
                id="misnamed-capture",
            ),
            pytest.param(FLIGHT_SC_POS, "is a file of SC-POS-PDS, not NOM-HK-PDS", id="other-apid"),
            pytest.param(FLIGHT_NOM_HK_CONSTRUCTION_RECORD, "is a file of PDS-CR, not NOM-HK-PDS", id="construction"),
            pytest.param(
                "LIBERA_INPUT_MANIFEST_01GDHWG4R0W8KXWY0KRDD6BZTT.json",
                "is not named as an L0 PDS file or a ground-test capture; see File Naming",
                id="manifest",
            ),
            pytest.param(
                "LIBERA_SDC_9999_ccsds_2025_318_12_00_00",
                "is not named as an L0 PDS file or a ground-test capture: .*9999",
                id="capture-of-no-libera-apid",
            ),
        ],
    )
    def test_file_that_is_not_an_l0_file_of_the_apid(self, name, message, l1a_input_manifest, l0_file):
        manifest = l1a_input_manifest(NOM_HK, DAY, l0_file(name))
        with pytest.raises(ValueError, match=message):
            run_algorithm(manifest)

    def test_ground_and_flight_files_together(self, l1a_input_manifest, l0_file):
        manifest = l1a_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), l0_file(GROUND_NOM_HK))
        with pytest.raises(ValueError, match="both ground-test captures .* and flight L0 PDS files"):
            run_algorithm(manifest)


@pytest.mark.usefixtures("l1a_processing_path")
class TestAcceptedManifest:
    """A manifest that passes the checks is parsed, and nothing is written when its day's times name another day."""

    def test_processing_step_from_the_argument(self, l1a_input_manifest, l0_file, parse_reached):
        manifest = l1a_input_manifest(None, DAY, l0_file(FLIGHT_NOM_HK))
        with pytest.raises(parse_reached):
            run_algorithm(manifest, "l1a-nom-hk")

    def test_times_naming_another_day_write_nothing(
        self, l1a_input_manifest, l0_file, l1a_processing_path, monkeypatch
    ):
        """A day whose only packets are around its leading midnight raises before any file is written."""
        times = np.array(["2028-02-14T23:40:00", "2028-02-14T23:55:00", "2028-02-15T00:00:00"], dtype="datetime64[us]")
        parsed = xr.Dataset(
            {"PKT_APID": ("PACKET", np.full(times.size, int(LiberaApid.icie_nom_hk)))},
            coords={"PACKET_ICIE_TIME": ("PACKET", times)},
            attrs={"algorithm_version": "1.2.3"},
        )
        monkeypatch.setattr(l1a_algorithm, "parse_packets_to_l1a_dataset", lambda *args, **kwargs: parsed)
        manifest = l1a_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK))

        with pytest.raises(ValueError, match="would be named for 2028-02-14, not 2028-02-15"):
            run_algorithm(manifest)

        assert list(l1a_processing_path.iterdir()) == []


class TestRequireTimeOnDay:
    """A product is written only when its time axis has a time on the day and its file would be named for the day."""

    @staticmethod
    def _require(*times):
        dataset = xr.Dataset(
            coords={"PACKET_ICIE_TIME": ("PACKET", np.array(times, dtype="datetime64[us]"))},
            attrs={"algorithm_version": "1.2.3"},
        )
        l1a_algorithm._require_time_on_day(
            dataset, "PACKET_ICIE_TIME", DataProductIdentifier.l1a_icie_nom_hk_decoded, date(2028, 2, 15)
        )

    def test_times_named_for_the_day_pass(self):
        self._require("2028-02-14T23:55:00", "2028-02-15T00:05:00")

    def test_times_only_in_the_buffers_raise(self):
        with pytest.raises(ValueError, match=r"no PACKET_ICIE_TIME time on 2028-02-15 \(2, all in its buffers\)"):
            self._require("2028-02-14T23:55:00", "2028-02-16T00:05:00")

    def test_no_times_raise(self):
        with pytest.raises(ValueError, match=r"no PACKET_ICIE_TIME time on 2028-02-15 \(none in its window\)"):
            self._require()

    @pytest.mark.parametrize(
        ("times", "named_for"),
        [
            pytest.param(("2028-02-14T23:55:00", "2028-02-15T00:00:00"), "2028-02-14", id="leading-midnight"),
            pytest.param(("2028-02-15T23:55:00", "2028-02-16T00:05:00"), "2028-02-16", id="trailing-midnight"),
            # A filename holds whole seconds, so its midpoint is 23:59:59.5 where the times' own is 00:00:00.25.
            pytest.param(("2028-02-14T23:59:59.6", "2028-02-15T00:00:00.9"), "2028-02-14", id="whole-seconds"),
        ],
    )
    def test_times_naming_another_day_raise(self, times, named_for):
        with pytest.raises(ValueError, match=f"would be named for {named_for}, not 2028-02-15"):
            self._require(*times)


@pytest.mark.parametrize(
    ("apid", "time_variable"),
    [
        (LiberaApid.icie_wfov_sci, "CAMERA_TIME"),
        (LiberaApid.jpss_sc_pos, "ADGPS_JPSS_TIME"),
        (LiberaApid.icie_nom_hk, "PACKET_ICIE_TIME"),
    ],
)
def test_product_time_variable(apid, time_variable):
    """The naming axis is camera time for WFOV SCI, the first sample group's time, else packet time."""
    assert l1a_algorithm._product_time_variable(apid) == time_variable
