"""Paired statistics for model-vs-model comparisons on shared items."""

import math
import random
from statistics import NormalDist


def holm(ps):
    if not ps:
        return []
    m = len(ps)
    indexed = sorted(enumerate(ps), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for i, (orig_idx, p) in enumerate(indexed):
        val = (m - i) * p
        val = max(val, running_max)
        val = min(val, 1.0)
        adjusted[orig_idx] = val
        running_max = val
    return adjusted


def items_needed(b, c, n, alpha=0.05, power=0.8):
    if n == 0 or b == c:
        return None
    pd = (b + c) / n
    d = (b - c) / n
    za = NormalDist().inv_cdf(1 - alpha / 2)
    zb = NormalDist().inv_cdf(power)
    value = (za * math.sqrt(pd) + zb * math.sqrt(pd - d * d)) ** 2 / (d * d)
    return math.ceil(value)


def paired_bootstrap_diff(pairs, b=2000, seed=20261119):
    if not pairs:
        return (0.0, 0.0)
    clusters = {}
    for a_correct, b_correct, cluster in pairs:
        clusters.setdefault(cluster, []).append((a_correct, b_correct))
    cluster_keys = list(clusters)
    n_clusters = len(cluster_keys)
    rng = random.Random(seed)
    diffs = []
    for _ in range(b):
        sample = []
        for _ in range(n_clusters):
            key = cluster_keys[rng.randrange(n_clusters)]
            sample.extend(clusters[key])
        mean_a = sum(a for a, _ in sample) / len(sample)
        mean_b = sum(bv for _, bv in sample) / len(sample)
        diffs.append(mean_a - mean_b)
    diffs.sort()
    lo = diffs[int(0.025 * (len(diffs) - 1))]
    hi = diffs[int(0.975 * (len(diffs) - 1))]
    return (lo, hi)


def resolved(p_holm, lo, hi, alpha=0.05):
    return p_holm < alpha and (lo > 0 or hi < 0)
