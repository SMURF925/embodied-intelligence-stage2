import json

import pytest

from stage2_5.labs.day15_baseline_report import (
    BaselineReport,
    load_report,
    make_mac_audit_report,
    save_report,
)


def test_mac_audit_report_is_valid_l0() -> None:
    report = make_mac_audit_report()
    assert report.evidence_level == "L0-audit"
    assert report.output_shapes == {}
    assert report.runtime_seconds is None
    assert report.validate() == []


def test_l1_requires_actual_forward_evidence() -> None:
    report = make_mac_audit_report()
    report.evidence_level = "L1-forward"
    errors = report.validate()
    assert any("output_shapes" in error for error in errors)
    assert any("finite model output" in error for error in errors)
    assert any("runtime_seconds" in error for error in errors)


def test_valid_l2_success_rate() -> None:
    report = make_mac_audit_report()
    report.evidence_level = "L2-closed-loop"
    report.output_shapes = {"action": [1, 16, 7]}
    report.output_finite = True
    report.runtime_seconds = 12.5
    report.episodes = 20
    report.successes = 13
    assert report.validate() == []
    assert report.success_rate == 0.65


def test_invalid_report_is_not_saved(tmp_path) -> None:
    report = make_mac_audit_report()
    report.commit = ""
    with pytest.raises(ValueError, match="commit"):
        save_report(report, tmp_path / "invalid.json")


def test_report_json_round_trip(tmp_path) -> None:
    report = make_mac_audit_report()
    path = save_report(report, tmp_path / "report.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "success_rate" in raw
    loaded = load_report(path)
    assert loaded == report
