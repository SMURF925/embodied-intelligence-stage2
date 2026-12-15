"""Day 15: evidence-aware report for a real policy baseline."""

from __future__ import annotations

import json
import math
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


EVIDENCE_LEVELS = {"L0-audit", "L1-forward", "L2-closed-loop"}
REVIEWED_COMMIT = "18a2accadf4e7a3531e56754102af5a24d2316da"


@dataclass
class BaselineReport:
    evidence_level: str
    repository: str
    commit: str
    checkpoint: str
    device: str
    task: str
    seed: int
    command: str
    input_shapes: dict[str, list[int]] = field(default_factory=dict)
    output_shapes: dict[str, list[int]] = field(default_factory=dict)
    output_finite: bool | None = None
    output_min: float | None = None
    output_max: float | None = None
    runtime_seconds: float | None = None
    peak_vram_gb: float | None = None
    episodes: int | None = None
    successes: int | None = None
    artifact_paths: list[str] = field(default_factory=list)
    package_versions: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    def validate(self) -> list[str]:
        """Return human-readable validation errors without mutating the report."""
        errors: list[str] = []
        required_text = {
            "repository": self.repository,
            "commit": self.commit,
            "checkpoint": self.checkpoint,
            "device": self.device,
            "task": self.task,
            "command": self.command,
        }
        if self.evidence_level not in EVIDENCE_LEVELS:
            errors.append(f"unknown evidence_level: {self.evidence_level}")
        for name, value in required_text.items():
            if not value.strip():
                errors.append(f"{name} must not be empty")

        numeric_values = {
            "output_min": self.output_min,
            "output_max": self.output_max,
            "runtime_seconds": self.runtime_seconds,
            "peak_vram_gb": self.peak_vram_gb,
        }
        for name, value in numeric_values.items():
            if value is not None and not math.isfinite(value):
                errors.append(f"{name} must be finite")

        if self.evidence_level in {"L1-forward", "L2-closed-loop"}:
            if not self.output_shapes:
                errors.append("L1/L2 requires output_shapes")
            if self.output_finite is not True:
                errors.append("L1/L2 requires finite model output")
            if self.runtime_seconds is None or self.runtime_seconds < 0:
                errors.append("L1/L2 requires non-negative runtime_seconds")

        if self.evidence_level == "L2-closed-loop":
            if self.episodes is None or self.episodes <= 0:
                errors.append("L2 requires episodes > 0")
            if self.successes is None or self.episodes is None:
                errors.append("L2 requires successes")
            elif not 0 <= self.successes <= self.episodes:
                errors.append("successes must be between 0 and episodes")
        return errors

    @property
    def success_rate(self) -> float | None:
        if self.episodes is None or self.successes is None or self.episodes == 0:
            return None
        return self.successes / self.episodes

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["success_rate"] = self.success_rate
        return data


def save_report(report: BaselineReport, path: str | Path) -> Path:
    errors = report.validate()
    if errors:
        raise ValueError("invalid baseline report: " + "; ".join(errors))
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def load_report(path: str | Path) -> BaselineReport:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data.pop("success_rate", None)
    return BaselineReport(**data)


def make_mac_audit_report() -> BaselineReport:
    return BaselineReport(
        evidence_level="L0-audit",
        repository="https://github.com/NVlabs/cosmos-policy",
        commit=REVIEWED_COMMIT,
        checkpoint="nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
        device=f"{platform.system()} {platform.machine()}; audit only",
        task="LIBERO-10 interface audit; no model execution",
        seed=15,
        command="read pinned README.md, SETUP.md, LIBERO.md and checkpoint model card",
        notes=(
            "L0 only; no Cosmos Policy checkpoint downloaded or executed. "
            "The available RTX 3060 Laptop GPU has 6 GiB VRAM; "
            "the reviewed README specifies 6.8 GB for LIBERO inference. "
            "Output and performance fields intentionally left empty."
        ),
    )


def main() -> None:
    report = make_mac_audit_report()
    output_path = save_report(
        report,
        Path(__file__).parents[1] / "artifacts" / "day15" / "baseline_report.json",
    )
    print("evidence level:", report.evidence_level)
    print("validation errors:", report.validate())
    print("report saved to:", output_path)


if __name__ == "__main__":
    main()
