"""Summarise results/ms/*.json: per model and split, success on singles, the
nine pool pairs (validation at k0, seen at k9), held-out pairs and the held-out
triple, as mean +- std over seeds."""
import glob
import json
import os
from collections import defaultdict

import numpy as np

from .collect import HELDOUT_PAIRS, HELDOUT_TRIPLE, SINGLES, TRAIN_PAIRS
from .train import RESULTS

ORDER = ["dp_unet", "mono_mlp", "mono_tf", "factorized", "factorized_local_unscoped", "factorized_local"]
LABEL = {"dp_unet": "Diffusion Policy (UNet)", "mono_mlp": "Monolithic MLP", "mono_tf": "Monolithic Transformer",
         "factorized": "Factorized (full obs)", "factorized_local_unscoped": "Factorized + local obs",
         "factorized_local": "Factorized + local obs + action scope"}
GROUPS = [("singles", SINGLES), ("pool pairs", TRAIN_PAIRS), ("held-out pairs", HELDOUT_PAIRS),
          ("held-out triple", HELDOUT_TRIPLE)]


def main():
    agg = defaultdict(lambda: defaultdict(list))
    per_combo = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(os.path.join(RESULTS, "*.json")):
        d = json.load(open(f))
        key = (d["model"], d["split"])
        r = d["results"]
        for g, cs in GROUPS:
            agg[key][g].append(np.mean([r[c]["success"] for c in cs]))
        for c, v in r.items():
            per_combo[key][c].append(v["success"])
    lines = [f"{'model':38s} {'split':5s} {'n':>2s} " + " ".join(f"{g:>16s}" for g, _ in GROUPS)]
    for split in ["k0", "k9"]:
        for m in ORDER:
            a = agg.get((m, split))
            if not a:
                continue
            cells = [f"{np.mean(a[g]):.3f}±{np.std(a[g]):.3f}" for g, _ in GROUPS]
            lines.append(f"{LABEL[m]:38s} {split:5s} {len(a['singles']):2d} " + " ".join(f"{c:>16s}" for c in cells))
        lines.append("")
    lines.append("Per held-out combination (mean over seeds):")
    for split in ["k0", "k9"]:
        for m in ORDER:
            pc = per_combo.get((m, split))
            if pc:
                lines.append(f"  {split} {LABEL[m]:38s} " + "  ".join(
                    f"{c}={np.mean(pc[c]):.2f}" for c in HELDOUT_PAIRS + HELDOUT_TRIPLE))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RESULTS, "summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
