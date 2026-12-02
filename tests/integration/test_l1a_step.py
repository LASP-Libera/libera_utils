"""Integration tests for the L1A processing step: real L0 packet files through ``run_l1a_step`` to written products.

Each test writes an input manifest as the L1A processing step hands it to the container, runs the step into a
``PROCESSING_PATH`` directory and checks the products and the output manifest it writes.
"""

import shutil
from datetime import date, datetime

import pytest
import xarray as xr

from libera_utils.constants import DataProductIdentifier, ProcessingStepIdentifier
from libera_utils.io.filenaming import LiberaDataProductFilename
from libera_utils.io.manifest import Manifest
from libera_utils.l1a import l1a_step
from libera_utils.l1a.l1a_step import run_l1a_step
from libera_utils.l1a.nom_hk_trim import TrimmedRunTooLongError, write_trimmed_nom_hk_products
from libera_utils.l1a.packets import parse_packets_to_l1a_dataset
from libera_utils.l1a.wfov_image_metadata import CAMERA_TIME_COORD

pytestmark = pytest.mark.integration

DITL_NOM_HK = "LIBERA_SDC_1057_ccsds_2025_318_12_00_00"
# The DITL NOM-HK file's packets fall on 2028-02-15, about a minute after 13:16 UTC.
DITL_DAY = datetime(2028, 2, 15)
IOV_DAY = datetime(2025, 12, 12)


def _written_products(processing_path):
    """The Libera data products in ``processing_path``, by filename."""
    return sorted(
        (LiberaDataProductFilename(path) for path in processing_path.glob("LIBERA_L1A_*.nc")),
        key=lambda filename: filename.path.name,
    )


def _output_manifest(output_manifest_path):
    """The output manifest's file basenames."""
    return sorted(path.split("/")[-1] for path in Manifest.from_file(output_manifest_path).files)


def test_nom_hk_day_passing_the_gate(l1a_step_input_manifest, l1a_processing_path, test_ditl_demux_path):
    """A NOM-HK day whose L0 spans cover the window writes the day's NOM-HK product, listed in the output manifest."""
    l0 = test_ditl_demux_path / DITL_NOM_HK
    spans = {DITL_NOM_HK: ["2028-02-14T23:00:00+00:00", "2028-02-16T01:00:00+00:00"]}
    input_manifest = l1a_step_input_manifest(ProcessingStepIdentifier.l1a_nom_hk, DITL_DAY, l0, l0_spans=spans)

    output_manifest_path = run_l1a_step(input_manifest)

    (product,) = _written_products(l1a_processing_path)
    assert product.data_product_id is DataProductIdentifier.l1a_icie_nom_hk_decoded
    assert product.applicable_date == date(2028, 2, 15)
    assert _output_manifest(output_manifest_path) == [product.path.name]
    assert Manifest.from_file(output_manifest_path).ulid_code == Manifest.from_file(input_manifest).ulid_code


def test_forced_short_day_writes_from_the_data_present(
    l1a_step_input_manifest, l1a_processing_path, test_ditl_demux_path
):
    """A day whose L0 spans fall short of the policy is written when forced."""
    l0 = test_ditl_demux_path / DITL_NOM_HK
    spans = {DITL_NOM_HK: ["2028-02-15T13:16:32+00:00", "2028-02-15T13:17:26+00:00"]}
    input_manifest = l1a_step_input_manifest(
        ProcessingStepIdentifier.l1a_nom_hk, DITL_DAY, l0, force=True, l0_spans=spans
    )

    run_l1a_step(input_manifest)

    (product,) = _written_products(l1a_processing_path)
    assert product.applicable_date == date(2028, 2, 15)


def test_sc_pos_is_named_from_its_data_time(l1a_step_input_manifest, l1a_processing_path, test_jpss4_pds_file_1):
    """SC-POS is named, and dated, from ``ADGPS_JPSS_TIME``, not from its packet time two and a half years earlier."""
    input_manifest = l1a_step_input_manifest(
        ProcessingStepIdentifier.l1a_sc_pos, datetime(2028, 5, 5), test_jpss4_pds_file_1, force=True
    )

    run_l1a_step(input_manifest)

    (product,) = _written_products(l1a_processing_path)
    assert product.data_product_id is DataProductIdentifier.l1a_jpss_sc_pos_decoded
    assert product.applicable_date == date(2028, 5, 5)
    with xr.open_dataset(product.path) as dataset:
        times = dataset["ADGPS_JPSS_TIME"].values
        assert product.filename_parts.utc_start.replace(tzinfo=None) == times.min().astype("datetime64[s]").item()
        assert dataset["PACKET_JPSS_TIME"].values.min().astype("datetime64[D]").item() == date(2025, 8, 19)


def test_wfov_is_named_from_camera_time(
    l1a_step_input_manifest, l1a_processing_path, test_ditl_camera_with_duplicate_packet, tmp_path, monkeypatch
):
    """WFOV is named, and dated, from ``CAMERA_TIME``, a day before its packets were sent.

    The DITL camera capture holds complete images; staged under a ground-capture name, with its 8-byte record headers
    skipped, it is a demuxed WFOV capture.
    """
    monkeypatch.setenv("SKIP_PACKET_HEADER_BYTES", "8")
    l0 = tmp_path / "LIBERA_SDC_1040_ccsds_2025_318_12_00_00"
    shutil.copyfile(test_ditl_camera_with_duplicate_packet, l0)
    input_manifest = l1a_step_input_manifest(
        ProcessingStepIdentifier.l1a_wfov_sci, datetime(2028, 2, 14), l0, force=True
    )

    run_l1a_step(input_manifest)

    (product,) = _written_products(l1a_processing_path)
    assert product.data_product_id is DataProductIdentifier.l1a_icie_wfov_sci_decoded
    assert product.applicable_date == date(2028, 2, 14)
    with xr.open_dataset(product.path) as dataset:
        times = dataset[CAMERA_TIME_COORD].values
        assert product.filename_parts.utc_start.replace(tzinfo=None) == times.min().astype("datetime64[s]").item()


def test_day_with_no_data_writes_nothing(l1a_step_input_manifest, l1a_processing_path, test_ditl_demux_path):
    """A forced day with no packets in its window raises and writes no file."""
    input_manifest = l1a_step_input_manifest(
        ProcessingStepIdentifier.l1a_nom_hk, datetime(2028, 2, 17), test_ditl_demux_path / DITL_NOM_HK, force=True
    )

    with pytest.raises(ValueError, match=r"no PACKET_ICIE_TIME time on 2028-02-17 \(none in its window\)"):
        run_l1a_step(input_manifest)

    assert list(l1a_processing_path.iterdir()) == []


def test_nom_hk_day_writes_the_trimmed_products(
    l1a_step_input_manifest, l1a_processing_path, test_iov_demux_nom_hk, tmp_path
):
    """A NOM-HK day with a calibration run writes the day's product and that run's TRIMMED product.

    The TRIMMED products are those the L1A Preprocessor writes for the day: its call, on the untrimmed decode with the
    default time variable, gives the same products, times and packet counts.
    """
    input_manifest = l1a_step_input_manifest(
        ProcessingStepIdentifier.l1a_nom_hk, IOV_DAY, test_iov_demux_nom_hk, force=True
    )

    output_manifest_path = run_l1a_step(input_manifest)

    products = _written_products(l1a_processing_path)
    decoded = [p for p in products if p.data_product_id is DataProductIdentifier.l1a_icie_nom_hk_decoded]
    trimmed = [p for p in products if p.data_product_id is not DataProductIdentifier.l1a_icie_nom_hk_decoded]
    assert len(decoded) == 1
    assert [p.data_product_id for p in trimmed] == [DataProductIdentifier.l1a_icie_nom_hk_swc_405nm_trimmed]
    with xr.open_dataset(trimmed[0].path) as dataset:
        assert dataset.sizes["PACKET"] == 188
    assert _output_manifest(output_manifest_path) == sorted(p.path.name for p in products)

    preprocessor_dir = tmp_path / "preprocessor"
    preprocessor_dir.mkdir()
    untrimmed = parse_packets_to_l1a_dataset([str(test_iov_demux_nom_hk)], 1057, ground_data=True)
    reference = write_trimmed_nom_hk_products(untrimmed, preprocessor_dir, source_product_filename=decoded[0].path)
    assert [r.data_product_id for r in reference] == [t.data_product_id for t in trimmed]
    for ref, written in zip(reference, trimmed, strict=True):
        assert ref.filename_parts.utc_start == written.filename_parts.utc_start
        assert ref.filename_parts.utc_end == written.filename_parts.utc_end
        with xr.open_dataset(ref.path) as ref_ds, xr.open_dataset(written.path) as written_ds:
            assert ref_ds.sizes["PACKET"] == written_ds.sizes["PACKET"]


def test_trimmed_run_too_long_lists_the_written_files_then_raises(
    l1a_step_input_manifest, l1a_processing_path, test_iov_demux_nom_hk, monkeypatch
):
    """When a run is too long to trim, the day's product and other TRIMMED products are listed before the step fails."""

    def _trim_then_raise(*args, **kwargs):
        written = write_trimmed_nom_hk_products(*args, **kwargs)
        raise TrimmedRunTooLongError("a run lasts past the day window", written)

    monkeypatch.setattr(l1a_step, "write_trimmed_nom_hk_products", _trim_then_raise)
    input_manifest = l1a_step_input_manifest(
        ProcessingStepIdentifier.l1a_nom_hk, IOV_DAY, test_iov_demux_nom_hk, force=True
    )

    with pytest.raises(TrimmedRunTooLongError, match="lasts past the day window"):
        run_l1a_step(input_manifest)

    (output_manifest_path,) = l1a_processing_path.glob("LIBERA_OUTPUT_MANIFEST_*.json")
    products = _written_products(l1a_processing_path)
    assert len(products) == 2
    assert _output_manifest(output_manifest_path) == sorted(p.path.name for p in products)
