"""Ground truth (main paper, Sec. 3).

For a query q and a track (one changing region, with a label in every image), a pair of images (i, j), i < j, is
*valid* if the track's labels fit q:
  addition   q = (None, s_a):  label[i] not in G_a, label[j] in G_a
  reduction  q = (s_b, None):  label[i] in G_b,     label[j] not in G_b
  transition q = (s_b, s_a):   label[i] in G_b,     label[j] in G_a
where G is the label group of a state. The *intervals* of q at a location are, per track, the valid pairs that contain
no other valid pair of the same track (t_b is the last image showing s_b, t_a the first showing s_a), merged over the
tracks of the location. A location is positive for q if it has at least one interval.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..data import Location
from ..queries import Query


def _clean(label) -> str:
    return str(label).strip().lower()


def valid_pairs(track, q: Query, groups: dict) -> list:
    labels = [_clean(x) for x in track]
    T = len(labels)
    gb, ga = groups.get(q.groups[0], set()), groups.get(q.groups[1], set())
    out = []
    if q.kind == "addition":
        inn = [lb in ga for lb in labels]
        out = [(i, j) for i in range(T) for j in range(i + 1, T) if not inn[i] and inn[j]]
    elif q.kind == "reduction":
        inn = [lb in gb for lb in labels]
        out = [(i, j) for i in range(T) for j in range(i + 1, T) if inn[i] and not inn[j]]
    else:
        out = [(i, j) for i in range(T) if labels[i] in gb for j in range(i + 1, T) if labels[j] in ga]
    return out


def minimal_pairs(pairs) -> list:
    """Pairs that contain no other pair of the set."""
    ps = set(pairs)
    return sorted((i, j) for (i, j) in ps if not any((a, b) != (i, j) and i <= a and b <= j for (a, b) in ps))


@dataclass
class GroundTruth:
    locations: list            # list[Location], fixed order
    queries: list              # list[Query]
    intervals: dict            # query key -> {location key: sorted list of (t_b, t_a)}   (positives only)
    valid: dict                # query key -> {location key: set of valid pairs}

    def __post_init__(self):
        self._T = {l.key: l.T for l in self.locations}

    def T(self, key) -> int:
        return self._T[key]


def build_ground_truth(locations: list[Location], queries: list[Query], groups: dict) -> GroundTruth:
    intervals, valid = {}, {}
    for q in queries:
        iv_q, va_q = {}, {}
        for loc in locations:
            ivs, vas = set(), set()
            for track in loc.tracks:
                vp = valid_pairs(track, q, groups)
                if vp:
                    vas.update(vp)
                    ivs.update(minimal_pairs(vp))
            if ivs:
                iv_q[loc.key], va_q[loc.key] = sorted(ivs), vas
        intervals[q.key], valid[q.key] = iv_q, va_q
    return GroundTruth(locations, list(queries), intervals, valid)
