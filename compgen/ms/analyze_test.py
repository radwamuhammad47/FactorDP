"""Summarise the frozen test set (results/ms_test/*.json): per model and data
source, mean +- std over seeds of success on the 19 test combinations with training
and novel objects, split by combination size, plus the dev pairs with novel objects.
Expert ceilings come from expert.json / expert_plan.json.

  python -m compgen.ms.analyze_test
"""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from .testset import DEV, TEST_COMBOS

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "ms_test")
LABEL = {"dp_unet": "Diffusion Policy (UNet)", "dp3": "DP3 (point cloud)", "smolvla": "SmolVLA (fine-tuned)",
         "mono_mlp": "Monolithic MLP", "mono_tf": "Monolithic Transformer",
         "mono_local_mlp": "Monolithic MLP + local obs", "mono_local_tf": "Monolithic Transformer + local obs", "factorized": "Factorized (full obs)",
         "factorized_local_unscoped": "Ours: local obs", "factorized_local": "Ours: local obs + scope",
         "interact_pair": "Ours + interaction term (pairs)"}
ORDER = list(LABEL)
SOURCE = {"": "opt", "ms_int": "opt", "ms_dp3": "opt", "ms_vla": "opt", "ms_plan": "plan", "ms_plan_int": "plan"}


def parse(fname):
    """results/ms_test/<dir>__<model>_<split>_s<seed>.json -> (source, model, split, seed)."""
    stem = os.path.basename(fname)[:-5]
    d, _, tag = stem.rpartition("__")
    m = re.match(r"(.+?)_(k\d)_s(\d+)$", tag) or re.match(r"(interact_pair)()_s(\d+)$", tag)
    if not m:
        return None
    model, split, seed = m.groups()
    return SOURCE.get(d, d), model, split or "k9", int(seed)


def groups():
    sizes = {k: [c for c in TEST_COMBOS if len(c) == k] for k in (3, 4, 5)}
    return [("test/train-obj", [f"train/{c}" for c in TEST_COMBOS]),
            ("test/novel-obj", [f"novel/{c}" for c in TEST_COMBOS]),
            ("3-way", [f"train/{c}" for c in sizes[3]]),
            ("4-way", [f"train/{c}" for c in sizes[4]]),
            ("5-way", [f"train/{c}" for c in sizes[5]]),
            ("dev/novel-obj", [f"novel/{c}" for c in DEV])]


def main():
    agg = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(os.path.join(OUT, "*.json")):
        if os.path.basename(f).startswith("expert"):
            continue
        key = parse(f)
        if key is None:
            continue
        r = json.load(open(f))
        for g, keys in groups():
            if all(k in r for k in keys):
                agg[key[:3]][g].append(np.mean([r[k]["success"] for k in keys]))
    G = [g for g, _ in groups()]
    lines = [f"{'source':6s} {'model':38s} {'split':5s} {'n':>2s} " + " ".join(f"{g:>15s}" for g in G)]
    for ex in ("expert.json", "expert_plan.json"):
        p = os.path.join(OUT, ex)
        if os.path.exists(p):
            e = json.load(open(p))
            cells = [f"{np.mean([e[k] for k in keys]):.3f}" if all(k in e for k in keys) else "-" for _, keys in groups()]
            lines.append(f"{'opt' if ex == 'expert.json' else 'plan':6s} {'EXPERT (ceiling)':38s} {'':5s} {'':>2s} "
                         + " ".join(f"{c:>15s}" for c in cells))
    for src in ("opt", "plan"):
        for split in ("k0", "k9"):
            for m in ORDER:
                a = agg.get((src, m, split))
                if not a:
                    continue
                n = max(len(v) for v in a.values())
                cells = [f"{np.mean(a[g]):.3f}±{np.std(a[g]):.3f}" if a.get(g) else "-" for g in G]
                lines.append(f"{src:6s} {LABEL[m]:38s} {split:5s} {n:2d} " + " ".join(f"{c:>15s}" for c in cells))
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, "summary.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
