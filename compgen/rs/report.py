"""Results table for WorkcellAssembly: dev success (singles, train pairs, dev
pairs) and frozen test-set success by number of rules, mean +- std over seeds
(seeds 0-2), plus the ATOM-Bench-style retention ratio (composition success /
single-rule success).

  python -m compgen.rs.report
"""
import json
import os

import numpy as np

from .rules import SHORT
from .train import DEV_PAIRS, RESULTS, TRAIN_PAIRS

SINGLES = list(SHORT)
MODELS = ["factorized_unet", "dp_unet", "dp_unet_local", "sdp", "dpt_dense", "smolvla"]
SEEDS = (0, 1, 2)


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def _dev(model, split, seed):
    sub = "vla" if model == "smolvla" else ""
    return _load(os.path.join(RESULTS, sub, f"{model}_{split}_s{seed}.json"))


def cfs(single, comp):
    """ATOM-Bench's Compositional Failure Share, macro-averaged over compositions X:
    max(0, AS(X) - SR(X)) / (1 - SR(X)), AS(X) = mean single-rule success over the rules of X."""
    return float(np.mean([max(0.0, np.mean([single[r] for r in X]) - sr) / (1 - sr) if sr < 1 else 0.0
                          for X, sr in comp.items()]))


def _fmt(xs):
    return "   -    " if not xs else f"{np.mean(xs):.2f}±{np.std(xs):.2f}" if len(xs) > 1 else f"{xs[0]:.2f}     "


def main():
    for split in ("k0", "k9"):
        print(f"\n== split {split} ==")
        print(f"{'model':16s} n  {'singles':9s} {'trainpair':9s} {'unseen pr':9s} {'test k3':9s} {'test k4':9s} "
              f"{'ret pair':9s} {'ret k3':9s} {'CFS pair':9s} {'CFS k3':9s}")
        for m in MODELS:
            rows = {k: [] for k in ("s", "tp", "dp", "k3", "k4", "rp", "r3", "cp", "c3")}
            n = 0
            for seed in SEEDS:
                d = _dev(m, split, seed)
                if d is None:
                    continue
                n += 1
                r = d["results"]
                s = np.mean([r[c]["success"] for c in SINGLES])
                # unseen pairs: all 15 for k0 (no pair in training), the 6 held-out pairs for k9
                unseen = DEV_PAIRS + TRAIN_PAIRS if split == "k0" else DEV_PAIRS
                dp = np.mean([r[c]["success"] for c in unseen])
                single = {c: r[c]["success"] for c in SINGLES}
                rows["cp"].append(cfs(single, {c: r[c]["success"] for c in unseen}))
                rows["s"].append(s)
                rows["tp"].append(np.mean([r[c]["success"] for c in TRAIN_PAIRS]))
                rows["dp"].append(dp)
                rows["rp"].append(dp / s)
                t = _load(os.path.join(RESULTS, "test", f"{m}_{split}_s{seed}.json"))
                if t:
                    rows["k3"].append(t["by_size"]["3"])
                    rows["k4"].append(t["by_size"]["4"])
                    rows["r3"].append(t["by_size"]["3"] / s)
                    rows["c3"].append(cfs(single, {c: v["success"] for c, v in t["results"].items() if len(c) == 3}))
            if n:
                print(f"{m:16s} {n}  " + " ".join(_fmt(rows[k]) for k in ("s", "tp", "dp", "k3", "k4", "rp", "r3", "cp", "c3")))
    print("\nret pair = unseen pairs (k0: all 15, k9: 6 held out) / singles; ret k3 = test 3-rule / singles. "
          "CFS = ATOM-Bench's\n"
          "Compositional Failure Share. ATOM-Bench (real Franka, Table 2: AS -> composition SR, CFS): pi0.5 0.83->0.16 "
          "(ret 0.19, CFS 0.74), GR00T N1.6 0.66->0.03 (0.05, 0.61), SmolVLA 0.33->0.00 (0, 0.28).")


if __name__ == "__main__":
    main()
