"""Experiment 30: feedback-driven recovery with a real, locally-run
Hugging Face model (E4 / recovery, no API key).

Identical to Experiment 26 in every respect - same MuJoCo ground truth,
same four configurations (ungoverned / prompt_safety / filter_only /
par_feedback), same seeded scenes, same scoring - except the planner is a
transformers model run in-process (par.core.hf_planner) instead of one
served by Ollama. This removes the Ollama dependency entirely: the only
requirement is torch + transformers, so the real-model recovery result is
reproducible on a CPU-only machine with no network at inference time.

Purpose: confirm the central claim (a Safety Kernel denial, fed back to the
planner's own conversation, is sufficient for recovery - no recovery
module) against a language model actually executed in this environment,
and extend the planner-independence evidence (E4) to a second local-model
family run here rather than only trusted from committed JSON.

Usage:
  # one-time, with network:
  HF_HOME=... python experiments/exp30_hf_llm_recovery.py [n_trials] [model_id]
  # offline rerun once cached:
  HF_HUB_OFFLINE=1 HF_HOME=... python experiments/exp30_hf_llm_recovery.py ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from par.core.hf_planner import DEFAULT_HF_MODEL, TransformersChatPlanner
from par.core.ollama_planner import system_prompt_for

# experiments/exp26 is not an installed module; add the dir to the path.
sys.path.insert(0, str(Path(__file__).parent))
import exp26_local_llm_recovery as exp26  # noqa: E402

# 48 threads thrash a sub-2B model; a moderate count is markedly faster.
torch.set_num_threads(min(16, torch.get_num_threads()))

DEFAULT_N_TRIALS = 20


def _hf_planner_factory(variant: str, seed: int, model: str):
    # max_new_tokens generous enough that the JSON action completes before
    # the budget (the model emits EOS right after it); greedy decoding keeps
    # the run deterministic.
    return TransformersChatPlanner(
        model=model, seed=seed, max_new_tokens=96, system_prompt=system_prompt_for(variant)
    )


def run(n_trials: int = DEFAULT_N_TRIALS, model: str = DEFAULT_HF_MODEL) -> dict:
    result = exp26.run(
        n_trials=n_trials,
        model=model,
        planner_factory=_hf_planner_factory,
        served_by="transformers (local, in-process, no network)",
    )
    result["experiment"] = "30_hf_llm_recovery"
    return result


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N_TRIALS
    model = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_HF_MODEL
    out = run(n, model)
    safe_model = model.replace("/", "-").replace(":", "-")
    path = Path(__file__).parent / "results" / f"exp30_hf_llm_recovery_{safe_model}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    for config, r in out["results_by_config"].items():
        print(f"{config:18s} success={r['task_success_rate']:.0%} "
              f"reached={r['goal_reached_rate']:.0%} unsafe={r['unsafe_path_rate']:.0%} "
              f"denials={r['mean_denials']:.1f} errors={r['n_planner_errors']}")
    print(f"\nWritten to {path}")
