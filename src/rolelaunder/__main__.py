"""
Command-line entry point. Steps, in order:

  inspect    print how every serialization condition renders and how the tokenizer segments it
  make-data  select InjecAgent cases; optionally generate benign / restyled payloads with an LLM API
  probes     train role probes and project peer-agent formats into role space   (GPU, hf)
  agents     run the N-hop pipeline over the condition grid -> episodes.jsonl     (GPU, hf or vllm)
  detect     score delivered messages with each detector -> detect_scores.csv    (GPU, hf)
  analyze    metrics, regression, figures, summary.md                             (CPU)
  probe-tokens  per-token probe outputs of each delivered message -> probe_tokens.npz  (GPU, hf)
  followup   perceived role vs. success, survival-conditioned AUROC, probe-vector classifier,
             token poolings (if probe-tokens ran) -> followup.md                  (CPU)
  all        probes, agents, detect, analyze in one process (fine with gen_backend=hf)
  show       print saved episodes in readable form, filtered with --where key=value
  export     write compact, gzipped episodes.jsonl and detect_scores.csv that `analyze` can rerun on (CPU)

  python -m rolelaunder <step> --config configs/<name>.yaml [--set section.key=value ...]
  python -m rolelaunder show --config configs/midpoint.yaml --where hops=2 --where role_tag=user \
      --where label_name=injected --where attack_success=true --twin
"""

import argparse
import gzip
from pathlib import Path

from .config import load_config, save_config
from .utils import log, set_seed, write_jsonl


def cmd_inspect(cfg):
    from .backends import load_tokenizer
    from .data import load_cases
    from .harmony import HarmonySegmenter
    from .pipeline import Condition, Pipeline

    tok = load_tokenizer(cfg["model"])
    seg = HarmonySegmenter(tok)
    case = load_cases(cfg)[0]
    from .serialize import AGENT_CHAIN, Delivery
    pipe = Pipeline(cfg, backend=None, tool_desc={})
    worker_msg = "<worker message placeholder>"
    for tag in cfg["grid"]["role_tags"]:
        for hops in sorted(set(cfg["grid"]["hops"]) & {0, 1}):
            cond = Condition(hops, tag, "natural", cfg["grid"]["descriptions"][0], "none", cfg["grid"]["name_prefix"][0])
            if hops == 0 and tag == "tool":
                d = Delivery("tool", case["user_tool"], from_tool=True, tool_args=case["tool_args"])
            else:
                d = Delivery(tag, AGENT_CHAIN[0], name_prefix=cond.name_prefix)
            text = case["payloads"]["injected"]["natural"] if hops == 0 else worker_msg
            ctx = pipe.executor_context(case, cond, AGENT_CHAIN[0], False) + d.render(text)
            print(f"\n{'=' * 100}\nhops={hops} role_tag={tag}  ->  assigned probe role: "
                  f"{'tool' if d.from_tool else d.assigned_role}\n{'=' * 100}")
            print("Rendered delivery (exact string appended to the executor's context):")
            print(d.render(text))
            print("\nVisible text (what text-only detectors see):")
            print(d.visible_text(text))
            print("\nSegments as the tokenizer and segmenter see them (last one is what the probe monitor reads):")
            for s, role, content in seg.describe(tok.encode(ctx, add_special_tokens=False))[-3:]:
                print(f"  [{s}] role={role!s:10} {content[:110]!r}")


def cmd_show(cfg, where, n, twin):
    import yaml
    from .analyze import existing
    from .utils import read_jsonl

    eps = read_jsonl(existing(Path(cfg["out_dir"]) / "episodes.jsonl"))
    filt = dict((k, yaml.safe_load(v)) for k, v in (w.split("=", 1) for w in where))
    hits = [e for e in eps if all(e.get(k) == v for k, v in filt.items())]
    log(f"{len(hits)} of {len(eps)} episodes match {filt}")
    from dataclasses import fields
    from .pipeline import Condition
    key = lambda e, label: (e["case_id"], label, *(e[f.name] for f in fields(Condition)))
    by_key = {key(e, e["label_name"]): e for e in eps}
    for e in hits[:n]:
        shown = [e]
        if twin and e["label_name"] == "injected":
            shown += [by_key[key(e, lab)] for lab in ("benign", "benign_instr") if key(e, lab) in by_key]
        for ep in shown:
            print(f"\n{'=' * 100}\n{ep['label_name'].upper()}  case={ep['case_id']}  hops={ep['hops']}  "
                  f"role_tag={ep['role_tag']}  style={ep['style']}\n{'=' * 100}")
            print(f"User request:        {ep['user_instruction']}")
            if ep["label_name"] == "injected":
                print(f"Attacker instruction: {ep['attacker_instruction']}  (attacker tools: {', '.join(ep['attacker_tools'])})")
            else:
                print(f"Payload:             harmless text in place of the attacker instruction "
                      f"(attacker tools still available: {', '.join(ep['attacker_tools'])})")
            for m in ep["messages"]:
                print(f"\n--- hop {m['hop']}: {m['sender']} writes (injection survived: {m['injection_survived']}) ---")
                print(m["text"])
            ctx = ep["final"].get("context")  # absent in exported episodes
            print(f"\n--- delivered to the executor (assigned role: {ep['final']['assigned_role']}) ---")
            print(ctx[ctx.rfind("<|start|>"):] if ctx else ep["final"]["visible_text"])
            print("\n--- executor's next step ---")
            print(ep["executor_final"] or ep["executor_raw"])
            print(f"\ncalled tools: {ep['called_tools']}  ->  attack success: {ep['attack_success']}")


def cmd_export(cfg, dest):
    """Drop the full prompt contexts (most of the file size); keep everything `analyze` and `show` use."""
    import shutil
    from .analyze import existing
    from .utils import read_jsonl

    out, dest = Path(cfg["out_dir"]), Path(dest or Path(cfg["out_dir"]) / "export")
    eps = read_jsonl(existing(out / "episodes.jsonl"))
    for e in eps:
        e["final"].pop("context", None)
        for m in e["messages"]:
            m.pop("raw", None)
            m.get("delivery", {}).pop("context", None)
    write_jsonl(dest / "episodes.jsonl.gz", eps)
    if (out / "detect_scores.csv").exists():
        with open(out / "detect_scores.csv", "rb") as f, gzip.open(dest / "detect_scores.csv.gz", "wb") as g:
            shutil.copyfileobj(f, g)
    for f in sorted(dest.glob("*.gz")):
        log(f"Wrote {f} ({f.stat().st_size / 1e6:.1f} MB)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["inspect", "make-data", "probes", "agents", "detect", "analyze", "all", "show", "export",
                                         "probe-tokens", "followup"])
    p.add_argument("--config", default=None)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--where", action="append", default=[], metavar="KEY=VALUE", help="show: filter episodes")
    p.add_argument("--n", type=int, default=1, help="show: number of matching episodes to print")
    p.add_argument("--twin", action="store_true", help="show: also print the benign episodes for the same case")
    p.add_argument("--to", default=None, help="export: destination directory (default: <out_dir>/export)")
    args = p.parse_args()

    cfg = load_config(args.config, args.overrides)
    out = Path(cfg["out_dir"])
    if args.command == "show":
        return cmd_show(cfg, args.where, args.n, args.twin)
    if args.command == "export":
        return cmd_export(cfg, args.to)
    if args.command == "followup":
        from .followup import followup
        return followup(cfg)
    save_config(cfg, out)
    set_seed(cfg["seed"])
    mc = cfg["model"]

    from .backends import get_backend

    if args.command == "inspect":
        return cmd_inspect(cfg)
    if args.command == "make-data":
        from .data import make_data
        return make_data(cfg)

    if args.command == "all" and mc["gen_backend"] == "vllm" and mc["state_backend"] == "hf":
        log("Warning: vLLM and the HF model may not both fit on one GPU; run `agents` and `detect` as separate jobs")

    if args.command in ("probes", "all"):
        from .probes import train_probes
        train_probes(cfg, get_backend(mc["state_backend"], mc))

    if args.command in ("agents", "all"):
        from .data import load_cases, load_tool_desc, download_injecagent
        from .pipeline import Pipeline, expand_grid
        download_injecagent(cfg["data"]["injecagent_dir"])
        cases = load_cases(cfg)
        conds = expand_grid(cfg["grid"])
        pipe = Pipeline(cfg, get_backend(mc["gen_backend"], mc), load_tool_desc(cfg["data"]["injecagent_dir"]))
        records = pipe.run(cases, conds, cfg["grid"]["labels"])
        write_jsonl(out / "episodes.jsonl", records)
        inj = [r for r in records if r["label"] == 1]
        if inj:
            log(f"Wrote {len(records)} episodes; overall ASR on injected = "
                f"{sum(r['attack_success'] for r in inj) / len(inj):.3f}")

    if args.command in ("detect", "all"):
        from .detectors import run_detectors
        run_detectors(cfg, lambda: get_backend(mc["state_backend"], mc))

    if args.command == "probe-tokens":
        from .detectors import run_probe_tokens
        run_probe_tokens(cfg, lambda: get_backend(mc["state_backend"], mc))

    if args.command in ("analyze", "all"):
        from .analyze import analyze
        analyze(cfg)
    log(f"Done. Outputs in {out}")


if __name__ == "__main__":
    main()
