import pytest

from stage2_5.labs.day09_pipeline_audit import PipelineAudit


def make_audit() -> PipelineAudit:
    return PipelineAudit(
        mode="audit",
        repository="https://github.com/zai-org/CogVideo",
        commit="abc123",
        model_id="THUDM/CogVideoX-2b",
        device="cpu-code-audit",
        dtype="n/a",
        seed=0,
        command="source inspection only",
        prompt="a moving square",
        component_locations={
            "vae": "pipeline.vae",
            "transformer": "pipeline.transformer",
            "scheduler": "pipeline.scheduler",
            "text_condition": "pipeline.encode_prompt",
            "export": "diffusers.utils.export_to_video",
        },
    )


def test_complete_audit_is_valid() -> None:
    assert make_audit().validate() == []


def test_missing_component_is_reported() -> None:
    report = make_audit()
    del report.component_locations["vae"]
    assert any("vae" in error for error in report.validate())


def test_inference_requires_runtime_and_output() -> None:
    report = make_audit()
    report.mode = "inference"
    errors = report.validate()
    assert any("output_path" in error for error in errors)
    assert any("runtime_seconds" in error for error in errors)


def test_json_round_trip(tmp_path) -> None:
    report = make_audit()
    path = tmp_path / "audit.json"
    report.save(path)
    assert PipelineAudit.load(path) == report


def test_invalid_report_is_not_saved(tmp_path) -> None:
    report = make_audit()
    report.commit = ""
    with pytest.raises(ValueError, match="commit"):
        report.save(tmp_path / "invalid.json")
