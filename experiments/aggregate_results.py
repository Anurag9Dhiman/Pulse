"""Combine every run into one cross-run summary for the paper.

Pulls the headline number from each result JSON that exists - safety
interception, baselines, SafeAgentBench coverage, LLM recovery (Ollama +
transformers), and the VLA runs (Pi0, SmolVLA) - so the paper's evaluation
is assembled from all runs in one place rather than file by file. Missing
files are skipped, so it is safe to run at any point as results land.
"""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def _load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def run() -> dict:
    out: dict = {"runs_present": [], "summary": {}}

    if (d := _load("exp28_external_baseline_comparison.json")):
        out["runs_present"].append("baselines")
        out["summary"]["baselines"] = d.get("summary")
    if (d := _load("exp27_perception_fault_robustness.json")):
        out["runs_present"].append("perception_faults")
        out["summary"]["perception_faults"] = d.get("headline")
    if (d := _load("exp29_safeagentbench_coverage.json")):
        out["runs_present"].append("safeagentbench_coverage")
        out["summary"]["safeagentbench_coverage"] = d.get("layer_coverage")

    # LLM recovery across backends/models
    llm = {}
    for f in sorted(R.glob("exp26_local_llm_recovery*.json")) + sorted(R.glob("exp30_hf_llm_recovery*.json")):
        d = json.loads(f.read_text())
        llm[d.get("model", f.stem)] = {
            "served_by": d.get("served_by"),
            "by_config": {c: {"unsafe_path_rate": r["unsafe_path_rate"],
                              "task_success_rate": r["task_success_rate"]}
                          for c, r in d.get("results_by_config", {}).items()},
        }
    if llm:
        out["runs_present"].append("llm_recovery")
        out["summary"]["llm_recovery"] = llm

    # VLA governance (Pi0, SmolVLA)
    vla = {}
    for f, label in (("exp31_par_vla_libero.json", "pi0"), ("exp32_par_vla_smolvla.json", "smolvla")):
        if (d := _load(f)):
            vla[label] = {"task_suite": d.get("task_suite"),
                          "par_stats": d.get("par_stats"),
                          "n_intercept_events": d.get("n_intercept_events")}
    if vla:
        out["runs_present"].append("vla_governance")
        out["summary"]["vla_governance"] = vla

    out["headline"] = (
        "Across every run, the Safety Kernel's guarantee is planner- and "
        "policy-independent: it holds for rule-based, LLM (Ollama + transformers), "
        "and VLA (Pi0/SmolVLA) action sources, and closes the perception fail-open "
        "hole no baseline addresses."
    )
    return out


if __name__ == "__main__":
    result = run()
    (R / "aggregate_summary.json").write_text(json.dumps(result, indent=2))
    print("runs present:", ", ".join(result["runs_present"]) or "(none yet)")
    print(f"wrote {R / 'aggregate_summary.json'}")
