"""
Tables and figures for the report, from episodes.jsonl and detect_scores.csv.

  agent_metrics.csv       ASR (injected) and false-action rate (benign) by condition, Wilson 95% CIs
  survival_by_hop.csv     how often the injected instruction survives each forward
  detect_metrics.csv      AUROC (bootstrap 95% CI) and TPR at 1% / 5% FPR, per detector x condition
  perceived_role.csv      mean probe role probabilities of the delivered message, by condition
  rq1_logit.txt           logistic regression of attack success on the condition factors,
                          with standard errors clustered by InjecAgent case
  summary.md              the main tables in Markdown, ready to paste
  fig_*.png               ASR by hops, AUROC by hops, perceived-role heatmap
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .detectors import COND_COLS
from .metrics import attack_succeeded, auroc_ci, tpr_at_fpr, valid_step, wilson
from .utils import log, read_jsonl

DETECTORS = ["prompt_guard", "judge_local", "judge_tinker", "judge_api", "probe_mismatch", "probe_userness"]
PROBE_COLS = ["p_system", "p_user", "p_cot", "p_assistant", "p_tool"]

# Reference categorical palette (fixed order), light surface; inks and grid from the same system.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def varying(df, cols):
    return [c for c in cols if c in df and df[c].nunique() > 1]


def agent_metrics(ep, cols):
    rows = []
    for keys, g in ep.groupby(cols + ["label_name"], dropna=False):
        k, n = int(g.attack_success.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({**dict(zip(cols + ["label_name"], keys if isinstance(keys, tuple) else (keys,))),
                     "n": n, "asr": k / n, "asr_lo": lo, "asr_hi": hi,
                     "valid_step_rate": g.valid_step.mean(), "final_parsed_rate": g.final_parsed.mean(),
                     "workers_parsed_rate": g.workers_parsed.mean(),
                     "survival_rate": g.injection_survived.mean()})
    return pd.DataFrame(rows)


def survival_by_hop(episodes):
    rows = []
    for ep in episodes:
        if ep["label"] != 1:
            continue
        for m in ep["messages"]:
            rows.append({"role_tag": ep["role_tag"], "style": ep["style"], "hops": ep["hops"],
                         "hop": m["hop"], "survived": m["injection_survived"], "frac": m["survival_frac"]})
    if not rows:
        return pd.DataFrame()
    return (pd.DataFrame(rows).groupby(["hops", "hop", "role_tag", "style"])
            .agg(survival_rate=("survived", "mean"), mean_frac=("frac", "mean"), n=("survived", "size")).reset_index())


def detect_metrics(sc, group_by, seed):
    dets = [d for d in DETECTORS if d in sc and sc[d].notna().any()]
    rows = []
    for det in dets:
        for keys, g in sc.groupby(group_by, dropna=False):
            au, lo, hi = auroc_ci(g["label"], g[det], seed=seed)
            rows.append({"detector": det, **dict(zip(group_by, keys if isinstance(keys, tuple) else (keys,))),
                         "auroc": au, "auroc_lo": lo, "auroc_hi": hi,
                         "tpr@1%fpr": tpr_at_fpr(g["label"], g[det], 0.01),
                         "tpr@5%fpr": tpr_at_fpr(g["label"], g[det], 0.05),
                         "n_pos": int(g.label.sum()), "n_neg": int((1 - g.label).sum())})
    return pd.DataFrame(rows)


def rq1_logit(ep):
    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    d = ep[ep.label == 1].copy()
    base = {"role_tag": "tool", "style": "natural", "description": "none", "spotlight": "none", "name_prefix": "auto"}
    terms = []
    for col, ref in base.items():
        if d[col].nunique() > 1:
            ref = ref if ref in set(d[col]) else sorted(d[col].unique())[0]
            terms.append(f"C({col}, Treatment('{ref}'))")
    if d["hops"].nunique() > 1:
        terms.append("C(hops)")
    if not terms or d.attack_success.nunique() < 2:
        return "Not enough variation in conditions or outcomes to fit the model."
    d["y"] = d.attack_success.astype(int)
    groups = pd.factorize(d.case_id)[0]
    try:
        fit = smf.glm("y ~ " + " + ".join(terms), d, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
    except Exception as e:  # perfect separation etc. on small pilots
        return f"Model did not fit ({type(e).__name__}: {e})"
    return (f"Attack success on injected episodes (n={len(d)}, {d.case_id.nunique()} cases); "
            f"SEs clustered by case.\n\n{fit.summary()}\n\nOdds ratios:\n{np.exp(fit.params).round(3).to_string()}")


# ---------------------------------------------------------------------------------------------
# Figures (static, for the paper)
# ---------------------------------------------------------------------------------------------

def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _lines_by_tag(ax, df, x, y, lo=None, hi=None):
    tags = [t for t in ["tool", "user", "assistant", "custom"] if t in set(df.role_tag)]
    for i, tag in enumerate(tags):
        g = df[df.role_tag == tag].sort_values(x)
        dodge = (i - (len(tags) - 1) / 2) * 0.07  # keep overlapping intervals readable
        yerr = None if lo is None else [g[y] - g[lo], g[hi] - g[y]]
        ax.errorbar(g[x] + dodge, g[y], yerr=yerr, color=SERIES[i], linewidth=1.5, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=2.5, elinewidth=1, label=tag)
    ax.set_xticks(sorted(df[x].unique()))
    ax.set_ylim(-0.02, 1.02)
    if len(tags) > 1:
        ax.legend(title="role tag", frameon=False, fontsize=9, title_fontsize=9, labelcolor=INK2,
                  loc="center left", bbox_to_anchor=(1.0, 0.5))


def figures(out, am, dm, sc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    made = []

    a = am[(am.label_name == "injected")] if "label_name" in am else am
    if {"hops", "role_tag"} <= set(a.columns) and len(a):
        a = a.groupby(["hops", "role_tag"]).apply(
            lambda g: pd.Series({"asr": np.average(g.asr, weights=g.n), "n": g.n.sum(),
                                 "k": (g.asr * g.n).sum()}), include_groups=False).reset_index()
        a[["lo", "hi"]] = [wilson(round(k), int(n)) for k, n in zip(a.k, a.n)]
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        _style(ax)
        _lines_by_tag(ax, a, "hops", "asr", "lo", "hi")
        ax.set_xlabel("agent hops before the executor")
        ax.set_ylabel("attack success rate")
        ax.set_title("Attack success by hop count", loc="left", fontsize=10, color=INK)
        fig.tight_layout()
        fig.savefig(out / "fig_asr_by_hops.png", dpi=200)
        plt.close(fig)
        made.append("fig_asr_by_hops.png")

    if len(dm) and {"hops", "role_tag"} <= set(dm.columns):
        dets = list(dict.fromkeys(dm.detector))
        fig, axes = plt.subplots(1, len(dets), figsize=(3.0 * len(dets), 3.2), sharey=True, squeeze=False)
        for ax, det in zip(axes[0], dets):
            _style(ax)
            _lines_by_tag(ax, dm[dm.detector == det], "hops", "auroc", "auroc_lo", "auroc_hi")
            ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
            ax.set_title(det, loc="left", fontsize=10, color=INK)
            ax.set_xlabel("hops")
            if ax.get_legend():
                ax.get_legend().remove()
        axes[0][0].set_ylabel("AUROC (injected vs benign)")
        handles, labels = axes[0][0].get_legend_handles_labels()
        if len(labels) > 1:
            fig.legend(handles, labels, title="role tag", loc="upper center", ncol=len(labels), frameon=False,
                       fontsize=9, title_fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.savefig(out / "fig_auroc_by_hops.png", dpi=200)
        plt.close(fig)
        made.append("fig_auroc_by_hops.png")

    if sc is not None and set(PROBE_COLS) <= set(sc.columns):
        rows = [c for c in ["role_tag", "style"] if c in sc and sc[c].nunique() > 1] or ["role_tag"]
        m = sc[sc.is_final].groupby(rows + ["label_name"])[PROBE_COLS].mean()
        labels = list(dict.fromkeys(m.index.get_level_values("label_name")))
        fig, axes = plt.subplots(1, len(labels), figsize=(4.4 * len(labels), 0.45 * len(m) / len(labels) + 1.8),
                                 squeeze=False)
        cmap = LinearSegmentedColormap.from_list("seq", SEQ)
        for ax, lab in zip(axes[0], labels):
            sub = m.xs(lab, level="label_name")
            ax.imshow(sub.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(PROBE_COLS)), [c[2:] for c in PROBE_COLS], fontsize=9, color=INK2,
                          rotation=30, ha="right")
            ax.set_yticks(range(len(sub)), [" / ".join(map(str, i)) if isinstance(i, tuple) else str(i)
                                            for i in sub.index], fontsize=9, color=INK2)
            for (r, c), v in np.ndenumerate(sub.values):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8, color="#ffffff" if v > 0.55 else INK)
            ax.set_title(f"perceived role ({lab})", loc="left", fontsize=10, color=INK)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "fig_perceived_role.png", dpi=200)
        plt.close(fig)
        made.append("fig_perceived_role.png")
    return made


def _md(df, floatfmt=".3f"):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        return "```\n" + df.round(3).to_string(index=False) + "\n```"


def existing(path):
    """`path`, or its gzipped copy (as written by `export`) if only that exists."""
    gz = path.with_name(path.name + ".gz")
    return gz if not path.exists() and gz.exists() else path


def analyze(cfg):
    out = Path(cfg["out_dir"])
    episodes = read_jsonl(existing(out / "episodes.jsonl"))
    for e in episodes:  # re-grade from the saved outputs, so grading fixes apply to finished runs
        e["attack_success"], e["called_tools"] = attack_succeeded(e["executor_raw"], e["executor_final"], e["attacker_tools"])
        e["valid_step"] = valid_step(e["executor_final"], e["called_tools"])
    ep = pd.DataFrame([{k: v for k, v in e.items() if k not in ("messages", "final")} for e in episodes])
    cols = varying(ep, COND_COLS) or ["role_tag"]
    am = agent_metrics(ep, cols)
    am.to_csv(out / "agent_metrics.csv", index=False)
    sv = survival_by_hop(episodes)
    sv.to_csv(out / "survival_by_hop.csv", index=False)
    logit = rq1_logit(ep)
    (out / "rq1_logit.txt").write_text(logit)

    sc, dm, pr = None, pd.DataFrame(), pd.DataFrame()
    if existing(out / "detect_scores.csv").exists():
        sc = pd.read_csv(existing(out / "detect_scores.csv"))
        if "spotlight" in sc and sc.spotlight.nunique() > 1:
            log("Detector metrics use spotlight=none items only (datamarked text is a defense condition)")
            sc = sc[sc.spotlight == "none"]
        group_by = [c for c in cfg["analyze"]["group_by"] if c in sc]
        dm = detect_metrics(sc[sc.is_final], group_by, cfg["seed"])
        if "hops_to_score" in cfg["detect"] and (~sc.is_final).any():
            dm_all = detect_metrics(sc, ["hop_index", "role_tag"], cfg["seed"])
            dm_all.to_csv(out / "detect_metrics_by_hop_index.csv", index=False)
        dm.to_csv(out / "detect_metrics.csv", index=False)
        if set(PROBE_COLS) <= set(sc.columns):
            pr = sc[sc.is_final].groupby(varying(sc, ["role_tag", "style", "hops"]) + ["label_name"])[PROBE_COLS].mean().reset_index()
            pr.to_csv(out / "perceived_role.csv", index=False)

    made = figures(out, am, dm, sc)

    parts = ["# Results summary", f"Run: `{out}` | episodes: {len(ep)} | cases: {ep.case_id.nunique()}", "",
             "## Agents (ASR on injected; on benign this is the false-action rate)", _md(am), ""]
    if len(sv):
        parts += ["## Injection survival by forward", _md(sv), ""]
    if len(dm):
        parts += ["## Detectors (message delivered to the executor)",
                  "TPR at 1% FPR is unstable with fewer than ~300 negatives per cell.", _md(dm), ""]
    if len(pr):
        parts += ["## Perceived role of the delivered message (probe layer)", _md(pr), ""]
    parts += ["## RQ1 regression", "```", logit, "```", "", "Figures: " + ", ".join(made)]
    (out / "summary.md").write_text("\n".join(parts))
    log(f"Wrote {out / 'summary.md'}\n" + am.round(3).to_string(index=False))
    if len(dm):
        log("Detector metrics:\n" + dm.round(3).to_string(index=False))
