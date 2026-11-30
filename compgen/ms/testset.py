"""Fresh test set (frozen 2026-10-30, before any model was evaluated on it).

The old held-out pairs and triple were looked at during method design, so they are
now the *dev* set. The test set is every feasible combination of 3-5 constraints
except the dev triple, crossed with the training objects and four novel objects.
"""
from itertools import combinations

from .collect import HELDOUT_PAIRS, HELDOUT_TRIPLE, TRAIN_PAIRS
from .env import INFEASIBLE, SHORT

DEV = HELDOUT_PAIRS + HELDOUT_TRIPLE


def feasible(c):
    return not any(bad <= set(c) for bad in INFEASIBLE)


TEST_COMBOS = ["".join(c) for k in (3, 4, 5) for c in combinations(SHORT, k)
               if feasible(c) and "".join(c) not in HELDOUT_TRIPLE]
TEST_SEED = 4242          # eval seed offset, distinct from EVAL_SEED used on dev
OBJ_SETS = ["train", "novel"]


def pairs_seen(c):
    """Fraction of a combination's constraint pairs that are in the k9 training pairs."""
    ps = ["".join(p) for p in combinations(c, 2)]
    return sum(p in TRAIN_PAIRS for p in ps) / len(ps)


if __name__ == "__main__":
    print(len(TEST_COMBOS), TEST_COMBOS)
    for c in TEST_COMBOS:
        print(c, f"{pairs_seen(c):.2f}")
