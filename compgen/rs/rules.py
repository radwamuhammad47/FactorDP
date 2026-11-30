"""The six WorkcellAssembly rules (no simulator dependency, so policy code can be
imported where robosuite is not installed)."""
import numpy as np

NAMES = ["obstacle", "duct", "gap", "tilted", "keyed", "force"]
SHORT = "OLGIYF"
NC = len(SHORT)


def combo_mask(combo):
    return np.array([float(c in combo) for c in SHORT])
