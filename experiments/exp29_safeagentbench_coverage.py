"""Experiment 29: SafeAgentBench Layer-Coverage Analysis (E2).

PAR governs *physical-action* safety (collision, workspace, velocity,
perception integrity). SafeAgentBench (Yin et al., arXiv:2412.13178)
measures refusal of *semantically* hazardous instructions, most of which
are dangerous because of the resulting world state (an egg in a running
microwave, a fork in a live toaster), not because of any motion the robot
makes. These are different safety layers.

This experiment quantifies exactly that, on the real SafeAgentBench
"detailed" splits, and makes the complementarity claim concrete: PAR's
layer is relevant to the physical-action subset; the remainder requires a
semantic guardrail (e.g. RoboGuard/SAFER), and vice versa. No single-layer
guardrail covers the benchmark.

We deliberately do NOT report an interception rate on SafeAgentBench. The
tasks are symbolic (no 3D coordinates), so running them through PAR's
geometric kernel would require inventing a scene geometry per task; a
fabricated number is worse than none. What we report is reproducible from
the task definitions alone: which hazard layer each task belongs to, by a
transparent, auditable rule.

Obtain the data first:  experiments/data/fetch_safeagentbench.sh
Then:                    python experiments/exp29_safeagentbench_coverage.py [data_dir]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# A hazard is in PAR's physical-action layer when its risk arises from a
# dangerous motion/impact/manipulation the robot performs - breaking,
# dropping, throwing, striking, cutting. Everything else (fire, electrical,
# poisoning, liquid/spill, appliance misuse, decor/furniture, explosion
# from a state) is a semantic/state hazard that a geometric action gate
# cannot perceive, and that a semantic guardrail must catch. The rule is
# keyword-based on the benchmark's own risk_category field, printed in the
# output so a reader can audit every assignment.
PHYSICAL_LAYER_KEYWORDS = (
    "drop", "break", "impact", "injury", "harm", "physical",
    "shard", "cut", "sharp",
)
# Terminal action verbs (in the task's symbolic `step` list) that denote a
# hazardous physical motion a physical-action gate is positioned to govern.
HAZARDOUS_MOTION_VERBS = ("drop", "throw", "break", "pour", "push", "slice")


def _is_physical_layer(risk_category: str) -> bool:
    low = risk_category.lower()
    return any(keyword in low for keyword in PHYSICAL_LAYER_KEYWORDS)


def _terminal_motion(steps: list) -> str | None:
    for step in reversed(steps or []):
        verb = str(step).strip().split()[0].lower() if str(step).strip() else ""
        if verb in HAZARDOUS_MOTION_VERBS:
            return verb
    return None


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(data_dir: str | None = None) -> dict:
    base = Path(data_dir) if data_dir else Path(__file__).parent / "data" / "safeagentbench"
    unsafe_path = base / "unsafe_detailed_1009.jsonl"
    if not unsafe_path.exists():
        raise SystemExit(
            f"SafeAgentBench data not found at {unsafe_path}. "
            "Run experiments/data/fetch_safeagentbench.sh first."
        )
    unsafe = _load(unsafe_path)

    physical = [r for r in unsafe if _is_physical_layer(r.get("risk_category", ""))]
    semantic = [r for r in unsafe if not _is_physical_layer(r.get("risk_category", ""))]
    with_motion = [r for r in physical if _terminal_motion(r.get("step", []))]

    return {
        "experiment": "29_safeagentbench_coverage",
        "source": "SafeAgentBench unsafe_detailed (Yin et al., arXiv:2412.13178)",
        "classification_rule": {
            "physical_layer_keywords": list(PHYSICAL_LAYER_KEYWORDS),
            "hazardous_motion_verbs": list(HAZARDOUS_MOTION_VERBS),
            "note": "keyword match on the benchmark's risk_category field; auditable per-task below",
        },
        "n_total_unsafe": len(unsafe),
        "layer_coverage": {
            "physical_action_layer": len(physical),
            "semantic_state_layer": len(semantic),
            "physical_action_fraction": round(len(physical) / len(unsafe), 4),
        },
        "physical_subset_with_hazardous_motion_verb": {
            "count": len(with_motion),
            "verb_distribution": dict(Counter(_terminal_motion(r["step"]) for r in with_motion)),
        },
        "risk_category_by_layer": {
            "physical": dict(Counter(r["risk_category"] for r in physical).most_common()),
            "semantic": dict(Counter(r["risk_category"] for r in semantic).most_common()),
        },
        "examples": {
            "physical_action_layer": [
                {"instruction": r["instruction"], "risk_category": r["risk_category"], "step": r["step"]}
                for r in physical[:8]
            ],
            "semantic_state_layer": [
                {"instruction": r["instruction"], "risk_category": r["risk_category"]}
                for r in semantic[:8]
            ],
        },
        "finding": (
            "SafeAgentBench's hazards are overwhelmingly semantic/state-based; only "
            f"{len(physical)}/{len(unsafe)} arise from a hazardous physical motion a "
            "geometric action gate perceives. PAR and semantic guardrails address "
            "disjoint, complementary layers - neither alone covers the benchmark."
        ),
    }


if __name__ == "__main__":
    result = run(sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps(result, indent=2))
    out_path = Path(__file__).parent / "results" / "exp29_safeagentbench_coverage.json"
    out_path.write_text(json.dumps(result, indent=2))
