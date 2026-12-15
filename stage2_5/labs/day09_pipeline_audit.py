"""Day 9 evidence schema for a real video pipeline audit or inference run."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


REQUIRED_COMPONENTS = {"vae", "transformer", "scheduler", "text_condition", "export"}


@dataclass
class PipelineAudit:
    mode: str
    repository: str
    commit: str
    model_id: str
    device: str
    dtype: str
    seed: int
    command: str
    prompt: str
    component_locations: dict[str, str]
    package_versions: dict[str, str] = field(default_factory=dict)
    output_path: str = ""
    output_shape: list[int] = field(default_factory=list)
    finite: bool | None = None
    runtime_seconds: float | None = None
    peak_vram_mb: float | None = None
    changed_input_changed_output: bool | None = None
    notes: str = ""

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.mode not in {"audit", "inference"}:
            errors.append("mode must be 'audit' or 'inference'")
        for name in ("repository", "commit", "model_id", "device", "dtype", "command"):
            if not getattr(self, name):
                errors.append(f"{name} is required")
        missing = REQUIRED_COMPONENTS - set(self.component_locations)
        if missing:
            errors.append(f"missing component locations: {sorted(missing)}")
        if self.mode == "inference":
            if not self.output_path:
                errors.append("output_path is required for inference")
            if not self.output_shape:
                errors.append("output_shape is required for inference")
            if self.finite is not True:
                errors.append("finite must be true for inference")
            if self.runtime_seconds is None or self.runtime_seconds <= 0:
                errors.append("positive runtime_seconds is required for inference")
            if self.changed_input_changed_output is None:
                errors.append("input response check is required for inference")
        return errors

    def save(self, path: str | Path) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("; ".join(errors))
        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "PipelineAudit":
        data: dict[str, Any] = json.loads(Path(path).read_text())
        return cls(**data)
