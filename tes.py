"""Frame scoring and temporal evidence selection for the TES paper."""

import numpy as np
from scipy.interpolate import PchipInterpolator


STRIDE = 3
REFINEMENT_RADIUS = 2
SIGMA = 2.5
GAMMA = 0.45
TEMPORAL_SCALE = 12.0
REDUNDANCY_WEIGHT = 0.5
MIN_DISCOUNT = 0.1
CENTER_WEIGHT = 0.25


def cluster_scores(values):
    """Order the three one-dimensional k-means clusters by relevance."""
    unique = np.unique(values)
    if len(unique) < 3:
        return np.zeros(len(values), dtype=int)
    centers = unique[[0, len(unique) // 2, -1]]
    for _ in range(50):
        labels = np.abs(values[:, None] - centers).argmin(axis=1)
        groups = [values[labels == i] for i in range(3)]
        if any(not len(group) for group in groups):
            return np.zeros(len(values), dtype=int)
        updated = np.array([group.mean() for group in groups])
        if np.array_equal(centers, updated):
            break
        centers = updated
    return centers.argsort().argsort()[labels]


def reconstruct_relevance(count, observe):
    """Score a coarse grid, refine it, and interpolate the missing positions."""
    if count < 1:
        raise ValueError('At least one candidate frame is required')
    coarse = sorted({*range(0, count, STRIDE), count - 1})
    coarse_scores = np.asarray(observe(coarse), dtype=float)
    if coarse_scores.shape != (len(coarse),) or not np.isfinite(coarse_scores).all():
        raise ValueError('The scorer must produce one finite score per observed frame')
    known = dict(zip(coarse, coarse_scores))
    refinement = set()
    for anchor, level in zip(coarse, cluster_scores(coarse_scores)):
        if level == 0:
            continue
        left = max(0, anchor - REFINEMENT_RADIUS)
        right = min(count, anchor + REFINEMENT_RADIUS + 1)
        refinement.update(range(left, right, 1 if level == 2 else 2))
    extra = sorted(refinement.difference(known))
    if extra:
        extra_scores = np.asarray(observe(extra), dtype=float)
        if extra_scores.shape != (len(extra),) or not np.isfinite(extra_scores).all():
            raise ValueError('The scorer must produce one finite score per observed frame')
        known.update(zip(extra, extra_scores))
    positions = sorted(known)
    values = np.asarray([known[pos] for pos in positions])
    if len(positions) == count:
        return values, len(positions)
    return PchipInterpolator(positions, values)(np.arange(count)), len(positions)


def evidence_regions(relevance):
    radius = int(np.ceil(3 * SIGMA))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / SIGMA) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(np.pad(relevance, radius, mode='edge'), kernel, mode='valid')
    previous = np.r_[-np.inf, smooth[:-1]]
    following = np.r_[smooth[1:], -np.inf]
    local = (smooth >= previous) & (smooth >= following) & ((smooth > previous) | (smooth > following))
    peaks = []
    for peak in sorted(np.flatnonzero(local), key=lambda i: (-smooth[i], i)):
        if all(abs(peak - other) > SIGMA for other in peaks):
            peaks.append(peak)
    regions = []
    for peak in sorted(peaks):
        left = right = int(peak)
        threshold = GAMMA * smooth[peak]
        while left > 0 and (smooth[left - 1] >= threshold or smooth[left - 1] > smooth[left]):
            left -= 1
        while right + 1 < len(smooth) and (smooth[right + 1] >= threshold or smooth[right + 1] > smooth[right]):
            right += 1
        segment = relevance[left:right + 1]
        variation = np.abs(np.diff(segment)).sum() / max(len(segment) - 1, 1)
        value = segment.sum() / np.sqrt(len(segment)) + variation
        regions.append((left, right, value))
    return regions


def allocate_budgets(regions, budget):
    """Allocate frames by discounted marginal utility, Eqs. (5)–(7)."""
    left, right, value = np.asarray(regions).T
    capacity = (right - left + 1).astype(int)
    scale = np.log1p(capacity)
    centers = (left + right) / 2
    budgets = np.zeros(len(regions), dtype=int)
    redundancy = np.zeros(len(regions))
    for _ in range(min(budget, int(capacity.sum()))):
        discount = np.maximum(MIN_DISCOUNT, 1 - REDUNDANCY_WEIGHT * redundancy)
        gain = value * np.exp(-budgets / scale) * -np.expm1(-1 / scale) * discount
        gain[budgets >= capacity] = -np.inf
        chosen = int(np.argmax(gain))
        if budgets[chosen] == 0:
            affinity = np.exp(-np.abs(centers - centers[chosen]) / TEMPORAL_SCALE)
            redundancy = np.maximum(redundancy, affinity)
        budgets[chosen] += 1
    return budgets


def in_bin_positions(relevance, left, right, budget):
    """Select the highest relevance in each of the region's temporal bins."""
    bins = np.array_split(np.arange(left, right + 1), budget)
    return [int(chunk[np.argmax(relevance[chunk])]) for chunk in bins]


def fill_largest_gaps(relevance, selected, budget):
    while len(selected) < budget:
        borders = [-1, *sorted(selected), len(relevance)]
        left, right = max(zip(borders, borders[1:]), key=lambda endpoints: endpoints[1] - endpoints[0])
        positions = np.arange(left + 1, right)
        center = (left + right) / 2
        radius = (right - left) / 2
        gain = relevance[positions] + CENTER_WEIGHT * (1 - np.abs(positions - center) / radius)
        selected.add(int(positions[np.argmax(gain)]))


def select_positions(scores, frame_budget):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or frame_budget < 1:
        raise ValueError('A finite, nonempty relevance vector and a positive budget are required')
    spread = np.ptp(scores)
    relevance = (scores - scores.min()) / spread if spread > 0 else np.zeros_like(scores)
    budget = min(frame_budget, len(relevance))
    regions = evidence_regions(relevance)
    allocation = allocate_budgets(regions, budget)
    selected = set()
    for (left, right, _), assigned in zip(regions, allocation):
        if assigned:
            selected.update(in_bin_positions(relevance, left, right, assigned))
    fill_largest_gaps(relevance, selected, budget)
    return sorted(selected)
