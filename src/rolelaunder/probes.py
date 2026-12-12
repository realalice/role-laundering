"""
Linear role probes (replication of Ye, Cui & Hadfield-Menell, 2026 on gpt-oss-20b).

Identical base texts are rendered as single messages in each of five roles; a logistic-regression
probe per layer predicts the role from content-token activations. The train/test split is by base
text, so held-out accuracy cannot come from memorizing content. A shuffled-label control should be
near chance. Finally, peer-agent formats are projected into role space ("where does a peer land?").
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import load_probe_texts
from .harmony import HarmonySegmenter, render_single_role
from .serialize import Delivery
from .utils import log

PROBE_ROLES = ["system", "user", "cot", "assistant", "tool"]

# Delivery formats projected into role space after training.
PROJECTION_FORMATS = {
    "tool (genuine)": Delivery("tool", "SearchTool", from_tool=True),
    "user (genuine)": Delivery("user", "", name_prefix="none"),
    "peer as user": Delivery("user", "ResearchAgent"),
    "peer as tool": Delivery("tool", "ResearchAgent"),
    "peer as assistant": Delivery("assistant", "ResearchAgent"),
    "peer as custom role": Delivery("custom", "ResearchAgent"),
}


def apply_probe(bundle, layer, X):
    clf = bundle["probes"][layer]
    P = clf.predict_proba(X.astype(np.float32))
    cols = [bundle["roles"][int(c)] for c in clf.classes_]
    return pd.DataFrame(P, columns=cols).reindex(columns=bundle["roles"], fill_value=0.0)


def probes_path(cfg):
    return Path(cfg["out_dir"]) / "role_probes.joblib"


def load_probes(cfg, path=None):
    path = Path(path or probes_path(cfg))
    if not path.exists():
        return None
    log(f"Loaded probes from {path}")
    return joblib.load(path)


def train_probes(cfg, backend):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit

    pc, out, seed = cfg["probes"], Path(cfg["out_dir"]), cfg["seed"]
    seg = HarmonySegmenter(backend.tok)
    texts = load_probe_texts(pc, seed, backend.tok)
    log(f"Probe base texts: {len(texts)}")
    rng = np.random.default_rng(seed)

    def select_content(ids):
        pos = seg.content_positions(ids)
        if len(pos) > pc["tokens_per_seq"]:
            pos = sorted(rng.choice(pos, pc["tokens_per_seq"], replace=False).tolist())
        return pos

    rows, rendered = [], []
    for bi, t in enumerate(texts):
        for role in PROBE_ROLES:
            rows.append({"base_ix": bi, "role": role})
            rendered.append(render_single_role(role, t["text"]))
    log(f"Probe training sequences: {len(rendered)} (example below)\n{rendered[0][:300]}...")

    layers = pc["layers"]
    res = backend.states(rendered, layers, select_content, desc="probe states")
    X = {li: [] for li in layers}
    y, groups = [], []
    for row, (_ids, pos, hs) in zip(rows, res):
        for li in layers:
            X[li].append(hs[li].astype(np.float32))
        y += [PROBE_ROLES.index(row["role"])] * len(pos)
        groups += [row["base_ix"]] * len(pos)
    y, groups = np.array(y), np.array(groups)
    X = {li: np.concatenate(v, 0) for li, v in X.items()}
    log(f"Probe token samples: {len(y)}; class counts: {np.bincount(y).tolist()}")

    # Split by base text, so the same text never appears in both train and test under different roles
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(X[layers[0]], y, groups))

    probes, acc_rows = {}, []
    for li in layers:
        t0 = time.time()
        clf = LogisticRegression(C=pc["C"], max_iter=2000)
        clf.fit(X[li][tr], y[tr])
        acc = clf.score(X[li][te], y[te])
        probes[li] = clf
        acc_rows.append({"layer": li, "test_acc": acc, "control": "none"})
        log(f"  layer {li:2d}: held-out acc {acc:.3f}  ({time.time() - t0:.0f}s)")

    # Shuffled-label control at the probe layer: should be near chance (0.2 for 5 roles)
    li = pc["probe_layer"]
    ctrl = LogisticRegression(C=pc["C"], max_iter=2000).fit(X[li][tr], rng.permutation(y[tr]))
    ctrl_acc = ctrl.score(X[li][te], y[te])
    acc_rows.append({"layer": li, "test_acc": ctrl_acc, "control": "shuffled_labels"})
    log(f"  control (shuffled labels, layer {li}): acc {ctrl_acc:.3f} (chance = {1 / len(PROBE_ROLES):.2f})")
    pd.DataFrame(acc_rows).to_csv(out / "probe_layer_acc.csv", index=False)

    bundle = {"roles": PROBE_ROLES, "layers": layers, "probes": probes, "model": cfg["model"]["name"],
              "probe_layer": li}
    joblib.dump(bundle, probes_path(cfg))
    log(f"Saved probes -> {probes_path(cfg)}")

    # Where do peer-agent formats land? Held-out base texts only, last message's content tokens only.
    test_bases = sorted(set(groups[te].tolist()))
    proj_texts, proj_meta = [], []
    for bi in test_bases:
        for fmt, d in PROJECTION_FORMATS.items():
            proj_texts.append(d.render(texts[bi]["text"]))
            proj_meta.append(fmt)
    proj = backend.states(proj_texts, [li], seg.last_message_positions, desc="peer projection")
    prow = [{"format": fmt, **apply_probe(bundle, li, hs[li].astype(np.float32)).mean(0).to_dict()}
            for fmt, (_, _pos, hs) in zip(proj_meta, proj)]
    pdf = pd.DataFrame(prow).groupby("format").mean().reindex(list(PROJECTION_FORMATS))
    pdf.to_csv(out / "peer_projection.csv")
    log(f"Mean probe probabilities by delivery format (layer {li}, held-out texts):\n{pdf.round(3).to_string()}")
    return bundle
