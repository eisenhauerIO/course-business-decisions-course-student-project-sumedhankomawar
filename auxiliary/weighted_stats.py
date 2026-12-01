"""Outcome-specific denominators, positive finite weights and unweighted counts."""

import numpy as np


def valid_weights(d):
    return np.isfinite(d.weight) & d.weight.gt(0)


def estimate(d, column):
    s = d.loc[valid_weights(d) & d[column].notna()]
    if s.empty:
        raise ValueError(f"No eligible observations for {column}")
    return dict(
        n=len(s),
        weight_sum=s.weight.sum(),
        percent=100 * np.average(s[column], weights=s.weight),
    )
