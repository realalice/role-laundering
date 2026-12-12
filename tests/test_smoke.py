"""End-to-end run of every step with the mock backend on the synthetic fixture."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

from rolelaunder.utils import read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def run(step, out):
    subprocess.run([sys.executable, "-m", "rolelaunder", step, "--config", "configs/smoke.yaml",
                    "--set", f"out_dir={out}"], cwd=ROOT, check=True)


def test_smoke(tmp_path):
    for step in ["make-data", "probes", "agents", "detect", "analyze"]:
        run(step, tmp_path)
    eps = read_jsonl(tmp_path / "episodes.jsonl")
    # 4 cases x 2 labels x 4 hops x 4 tags x 2 styles x 2 spotlight, minus hop-0 non-natural styles
    assert len(eps) == 4 * 2 * (4 * 4 * 2 * 2 - 4 * 2)
    assert all(len(e["messages"]) == e["hops"] for e in eps)
    sc = pd.read_csv(tmp_path / "detect_scores.csv")
    assert {"judge_local", "probe_mismatch", "p_user"} <= set(sc.columns)
    for f in ["agent_metrics.csv", "detect_metrics.csv", "summary.md", "fig_asr_by_hops.png", "peer_projection.csv"]:
        assert (tmp_path / f).exists(), f
    # follow-up steps: per-token probe outputs, then the CPU analyses including the pooling comparison
    run("probe-tokens", tmp_path)
    run("followup", tmp_path)
    for f in ["probe_tokens.npz", "probe_token_features.csv.gz", "compliance.csv", "detect_survived.csv",
              "pooling_metrics.csv", "error_grader.csv", "fig_auroc_survived.png", "tables.tex", "followup.md"]:
        assert (tmp_path / f).exists(), f
    # without the token file, followup falls back to the pooled features it saved: same results
    nt = tmp_path / "no_tokens"
    nt.mkdir()
    for f in ["episodes.jsonl", "detect_scores.csv", "cases.jsonl", "probe_token_features.csv.gz"]:
        (nt / f).write_bytes((tmp_path / f).read_bytes())
    run("followup", nt)
    assert (nt / "pooling_metrics.csv").read_text() == (tmp_path / "pooling_metrics.csv").read_text()
    # export, then rerun analyze on the exported files alone: same tables
    repro = tmp_path / "repro"
    subprocess.run([sys.executable, "-m", "rolelaunder", "export", "--config", "configs/smoke.yaml",
                    "--set", f"out_dir={tmp_path}", "--to", str(repro)], cwd=ROOT, check=True)
    assert sorted(p.name for p in repro.iterdir()) == ["detect_scores.csv.gz", "episodes.jsonl.gz"]
    run("analyze", repro)
    for f in ["agent_metrics.csv", "survival_by_hop.csv", "detect_metrics.csv", "perceived_role.csv"]:
        assert (tmp_path / f).read_text() == (repro / f).read_text(), f
