"""Tests for the L1A processing step's manifest checks, which refuse a run before any packet is parsed."""

from datetime import date, datetime

import numpy as np
import pytest
import xarray as xr

from libera_utils.constants import LiberaApid, ProcessingStepIdentifier
from libera_utils.io.manifest import ProcessingStepIdMismatchError
from libera_utils.l1a import l1a_step
from libera_utils.l1a.l1a_step import DayCoverageIncompleteError, run_l1a_step

DAY = datetime(2028, 2, 15)
NOM_HK = ProcessingStepIdentifier.l1a_nom_hk
FLIGHT_NOM_HK = "P1591057AAAAAAAAAAAAAT25255141303501.PDS"
FLIGHT_NOM_HK_CONSTRUCTION_RECORD = "P1591057AAAAAAAAAAAAAT25255141303500.PDS"
FLIGHT_SC_POS = "P1590011AAAAAAAAAAAAAT25255141303501.PDS"
GROUND_NOM_HK = "LIBERA_SDC_1057_ccsds_2025_318_12_00_00"
FULL_DAY_SPAN = ["2028-02-14T23:00:00+00:00", "2028-02-16T01:00:00+00:00"]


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

    monkeypatch.setattr(l1a_step, "parse_packets_to_l1a_dataset", _parse)


@pytest.fixture
def parse_reached(monkeypatch):
    """Stop a run with ``ParseReached`` when it gets as far as parsing packets."""

    class ParseReached(Exception):
        pass

    def _parse(*args, **kwargs):
        raise ParseReached()

    monkeypatch.setattr(l1a_step, "parse_packets_to_l1a_dataset", _parse)
    return ParseReached


@pytest.mark.usefixtures("l1a_processing_path", "parse_not_reached")
class TestRefusals:
    """A manifest the step cannot run is refused, naming what to fix, before any packet is parsed."""

    def test_missing_processing_step_id(self, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(None, DAY, l0_file(FLIGHT_NOM_HK), force=True)
        with pytest.raises(ValueError, match=r'configuration\["processing_step_id"\]'):
            run_l1a_step(manifest)

    @pytest.mark.parametrize("step", ["l1a-nope", "l1b-rad"])
    def test_unknown_or_non_l1a_processing_step_id(self, step, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(step, DAY, l0_file(FLIGHT_NOM_HK), force=True)
        with pytest.raises(ValueError, match=rf"{step!r} is not a L1A processing step.*processing_step_id"):
            run_l1a_step(manifest)

    def test_processing_step_id_disagreeing_with_the_argument(self, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), force=True)
        with pytest.raises(ProcessingStepIdMismatchError):
            run_l1a_step(manifest, ProcessingStepIdentifier.l1a_sc_pos)

    def test_processing_path_not_set(self, l1a_step_input_manifest, l0_file, monkeypatch):
        monkeypatch.delenv("PROCESSING_PATH")
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), force=True)
        with pytest.raises(ValueError, match="PROCESSING_PATH environment variable is not set"):
            run_l1a_step(manifest)

    def test_missing_start_time(self, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(NOM_HK, None, l0_file(FLIGHT_NOM_HK), force=True)
        with pytest.raises(ValueError, match=r'configuration\["start_time"\] is None'):
            run_l1a_step(manifest)

    def test_malformed_start_time(self, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(
            NOM_HK, None, l0_file(FLIGHT_NOM_HK), force=True, configuration={"start_time": "2028-02-15"}
        )
        with pytest.raises(ValueError, match=r'configuration\["start_time"\] is \'2028-02-15\''):
            run_l1a_step(manifest)

    @pytest.mark.parametrize("force", ["true", 1, "false"])
    def test_force_that_is_not_a_boolean(self, force, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), force=force)
        with pytest.raises(ValueError, match=r'configuration\["force"\] is .*, which is not a boolean'):
            run_l1a_step(manifest)

    def test_no_files(self, l1a_step_input_manifest):
        manifest = l1a_step_input_manifest(NOM_HK, DAY, force=True)
        with pytest.raises(ValueError, match="lists no file"):
            run_l1a_step(manifest)

    @pytest.mark.parametrize(
        ("name", "message"),
        [
            pytest.param("notes.txt", "is not named as an L0 PDS file or a ground-test capture", id="not-l0"),
            pytest.param(
                "LIBERA_SDC_1057_ccsds_2025_318_13_16_34",
                "is not named as an L0 PDS file or a ground-test capture: Bin start",
                id="misnamed-capture",
            ),
            pytest.param(FLIGHT_SC_POS, "is a file of SC-POS-PDS, not NOM-HK-PDS", id="other-apid"),
            pytest.param(FLIGHT_NOM_HK_CONSTRUCTION_RECORD, "is a file of PDS-CR, not NOM-HK-PDS", id="construction"),
            pytest.param(
                "LIBERA_INPUT_MANIFEST_01GDHWG4R0W8KXWY0KRDD6BZTT.json",
                "is a ManifestFilename, not an L0",
                id="manifest",
            ),
        ],
    )
    def test_file_that_is_not_an_l0_file_of_the_apid(self, name, message, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(name), force=True)
        with pytest.raises(ValueError, match=message):
            run_l1a_step(manifest)

    def test_ground_and_flight_files_together(self, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), l0_file(GROUND_NOM_HK), force=True)
        with pytest.raises(ValueError, match="both ground-test captures .* and flight L0 PDS files"):
            run_l1a_step(manifest)

    @pytest.mark.parametrize("force", [None, False])
    def test_unforced_without_l0_spans(self, force, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), force=force)
        with pytest.raises(ValueError, match=r'configuration\["l0_spans"\] is None.*set configuration\["force"\] true'):
            run_l1a_step(manifest)

    @pytest.mark.parametrize(
        ("spans", "message"),
        [
            pytest.param({}, f"has no span for listed file {FLIGHT_NOM_HK}", id="file-without-span"),
            pytest.param(
                {FLIGHT_NOM_HK: FULL_DAY_SPAN, "other.PDS": FULL_DAY_SPAN},
                r"names files the manifest does not list: \['other.PDS'\]",
                id="span-for-unlisted-file",
            ),
            pytest.param({FLIGHT_NOM_HK: ["yesterday", "today"]}, "not a pair of ISO 8601 times", id="not-iso"),
            pytest.param({FLIGHT_NOM_HK: [FULL_DAY_SPAN[0]]}, "not a pair of ISO 8601 times", id="one-time"),
            pytest.param(
                {FLIGHT_NOM_HK: ["2028-02-14T23:00:00", "2028-02-16T01:00:00"]}, "have no UTC offset", id="naive"
            ),
        ],
    )
    def test_malformed_l0_spans(self, spans, message, l1a_step_input_manifest, l0_file):
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), l0_spans=spans)
        with pytest.raises(ValueError, match=message):
            run_l1a_step(manifest)

    def test_unforced_short_day_fails_the_coverage_gate(self, l1a_step_input_manifest, l0_file):
        """A day whose L0 spans fall short of the APID's policy fails, saying how short and how to force it."""
        spans = {FLIGHT_NOM_HK: ["2028-02-15T13:16:32+00:00", "2028-02-15T13:17:26+00:00"]}
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), l0_spans=spans)
        with pytest.raises(DayCoverageIncompleteError) as excinfo:
            run_l1a_step(manifest)

        message = str(excinfo.value)
        assert "APID 1057 (icie_nom_hk) L0 for 2028-02-15" in message
        assert "fraction day coverage policy" in message
        assert "do not reach both window edges" in message
        assert "cover 0.001 of the window against 0.950 required" in message
        assert 'set configuration["force"] true' in message


@pytest.mark.usefixtures("l1a_processing_path")
class TestGate:
    """A run that passes its checks, or is forced, goes on to parse the packets."""

    def test_covered_day_passes_the_gate(self, l1a_step_input_manifest, l0_file, parse_reached):
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), l0_spans={FLIGHT_NOM_HK: FULL_DAY_SPAN})
        with pytest.raises(parse_reached):
            run_l1a_step(manifest)

    @pytest.mark.parametrize(
        "l0_spans",
        [None, {FLIGHT_NOM_HK: ["2028-02-15T13:16:32+00:00", "2028-02-15T13:17:26+00:00"]}],
        ids=["no-spans", "short-spans"],
    )
    def test_forced_run_skips_the_gate(self, l0_spans, l1a_step_input_manifest, l0_file, parse_reached):
        manifest = l1a_step_input_manifest(NOM_HK, DAY, l0_file(FLIGHT_NOM_HK), force=True, l0_spans=l0_spans)
        with pytest.raises(parse_reached):
            run_l1a_step(manifest)

    def test_processing_step_from_the_argument(self, l1a_step_input_manifest, l0_file, parse_reached):
        manifest = l1a_step_input_manifest(None, DAY, l0_file(FLIGHT_NOM_HK), force=True)
        with pytest.raises(parse_reached):
            run_l1a_step(manifest, "l1a-nom-hk")


class TestRequireTimeOnDay:
    """A product is written only when its time axis has a time on the day itself."""

    @staticmethod
    def _dataset(*times):
        return xr.Dataset(coords={"PACKET_ICIE_TIME": ("PACKET", np.array(times, dtype="datetime64[us]"))})

    def test_time_on_the_day_passes(self):
        dataset = self._dataset("2028-02-14T23:55:00", "2028-02-15T00:00:00")
        l1a_step._require_time_on_day(dataset, "PACKET_ICIE_TIME", LiberaApid.icie_nom_hk, date(2028, 2, 15))

    def test_times_only_in_the_buffers_raise(self):
        dataset = self._dataset("2028-02-14T23:55:00", "2028-02-16T00:05:00")
        with pytest.raises(ValueError, match=r"no PACKET_ICIE_TIME time on 2028-02-15 \(2, all in its buffers\)"):
            l1a_step._require_time_on_day(dataset, "PACKET_ICIE_TIME", LiberaApid.icie_nom_hk, date(2028, 2, 15))

    def test_no_times_raise(self):
        with pytest.raises(ValueError, match=r"no PACKET_ICIE_TIME time on 2028-02-15 \(none in its window\)"):
            l1a_step._require_time_on_day(
                self._dataset(), "PACKET_ICIE_TIME", LiberaApid.icie_nom_hk, date(2028, 2, 15)
            )
