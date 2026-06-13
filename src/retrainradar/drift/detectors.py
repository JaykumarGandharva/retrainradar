"""Distribution-drift detectors.

A detector compares a *reference* sample (what the model was trained on) against
a *current* sample (recent production traffic) and returns a bounded severity in
[0, 1] plus the raw statistic. Two complementary tests are provided because they
fail in different ways:

  - PSI is robust and interpretable but bins the data, so it is blind to shifts
    that preserve bin masses.
  - The two-sample KS test is bin-free and sensitive to shape changes, but its
    p-value collapses to ~0 on large samples even for trivial shifts, so we lean
    on the statistic (max CDF gap) rather than significance.

The decision layer consumes `DriftReport`, never the detectors directly, so the
statistical method can change without touching policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

Number = float


class DriftMethod(str, Enum):
    PSI = "psi"
    KS = "ks"


@dataclass(frozen=True, slots=True)
class FeatureDrift:
    feature: str
    method: DriftMethod
    statistic: float
    severity: float  # normalised to [0, 1]


@dataclass(frozen=True, slots=True)
class DriftReport:
    features: tuple[FeatureDrift, ...]

    @property
    def max_severity(self) -> float:
        return max((f.severity for f in self.features), default=0.0)

    @property
    def drifted(self) -> tuple[FeatureDrift, ...]:
        # 0.2 is the conventional PSI "moderate shift" line, reused as a default
        # surfacing threshold; the decision layer applies its own action cutoffs.
        return tuple(f for f in self.features if f.severity >= 0.2)


def _quantile_edges(values: Sequence[Number], bins: int) -> list[float]:
    ordered = sorted(values)
    n = len(ordered)
    edges = [ordered[0]]
    for i in range(1, bins):
        idx = int(round(i * n / bins))
        idx = min(max(idx, 0), n - 1)
        edges.append(ordered[idx])
    edges.append(ordered[-1])
    # collapse duplicate edges from low-cardinality data so bins stay monotonic
    deduped: list[float] = []
    for e in edges:
        if not deduped or e > deduped[-1]:
            deduped.append(e)
    return deduped


def _bin_counts(values: Sequence[Number], edges: list[float]) -> list[int]:
    counts = [0] * (len(edges) - 1)
    last = len(counts) - 1
    for v in values:
        # binary search would be faster, but inputs here are sample windows
        # (thousands, not millions); clarity wins until profiling says otherwise
        placed = False
        for b in range(last + 1):
            if v <= edges[b + 1]:
                counts[b] += 1
                placed = True
                break
        if not placed:
            counts[last] += 1
    return counts


def population_stability_index(
    reference: Sequence[Number],
    current: Sequence[Number],
    bins: int = 10,
) -> float:
    if len(reference) < bins or len(current) < bins:
        raise ValueError(f"need at least {bins} samples per population for PSI")

    edges = _quantile_edges(reference, bins)
    ref_counts = _bin_counts(reference, edges)
    cur_counts = _bin_counts(current, edges)
    ref_total, cur_total = sum(ref_counts), sum(cur_counts)

    # Laplace smoothing keeps empty bins from sending PSI to infinity, which
    # would otherwise let a single unseen bin dominate the whole signal.
    k = len(ref_counts)
    psi = 0.0
    for r, c in zip(ref_counts, cur_counts):
        ref_frac = (r + 1) / (ref_total + k)
        cur_frac = (c + 1) / (cur_total + k)
        psi += (cur_frac - ref_frac) * math.log(cur_frac / ref_frac)
    return psi


def ks_statistic(reference: Sequence[Number], current: Sequence[Number]) -> float:
    """Two-sample Kolmogorov–Smirnov statistic: max gap between empirical CDFs."""
    if not reference or not current:
        raise ValueError("both populations must be non-empty for KS")

    ref = sorted(reference)
    cur = sorted(current)
    nr, nc = len(ref), len(cur)
    i = j = 0
    d = 0.0
    while i < nr and j < nc:
        # advance past all tied values on both sides together, otherwise equal
        # samples produce a spurious non-zero gap mid-scan
        v = min(ref[i], cur[j])
        while i < nr and ref[i] == v:
            i += 1
        while j < nc and cur[j] == v:
            j += 1
        d = max(d, abs(i / nr - j / nc))
    return d


def _psi_severity(psi: float) -> float:
    # PSI is unbounded; map it through the well-known 0.1/0.2 interpretation
    # bands onto [0, 1] so the decision layer reasons in one currency.
    return min(psi / 0.5, 1.0)


def detect(
    reference: dict[str, Sequence[Number]],
    current: dict[str, Sequence[Number]],
    method: DriftMethod = DriftMethod.PSI,
    bins: int = 10,
) -> DriftReport:
    shared = reference.keys() & current.keys()
    if not shared:
        raise ValueError("reference and current share no feature columns")

    results: list[FeatureDrift] = []
    for feature in sorted(shared):
        ref_vals, cur_vals = reference[feature], current[feature]
        if method is DriftMethod.PSI:
            stat = population_stability_index(ref_vals, cur_vals, bins)
            sev = _psi_severity(stat)
        else:
            stat = ks_statistic(ref_vals, cur_vals)
            sev = stat  # KS statistic already lives in [0, 1]
        results.append(FeatureDrift(feature, method, stat, sev))
    return DriftReport(tuple(results))
