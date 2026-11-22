"""Change queries.

A change query is q = (s_b, s_a): an addition (None, s_a), a reduction (s_b, None), or a transition (s_b, s_a).
FCEarth is evaluated on 32 queries and FCPrague on 42 (25 shared with FCEarth and 17 for changes common in a city).
Every query has a text (what the text-based baselines read), its two states (what ChangeScan reads), the label groups
that define its ground truth, and four paraphrases (used by the baselines that average five wordings).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from importlib import resources
from typing import Optional

KINDS = ("addition", "reduction", "transition")


@dataclass(frozen=True)
class Query:
    key: str
    kind: str
    text: str
    before: Optional[str]          # s_b, None for an addition
    after: Optional[str]           # s_a, None for a reduction
    groups: tuple = (None, None)   # label groups of s_b and s_a (ground truth only)
    paraphrases: tuple = ()

    @property
    def states(self):
        return [s for s in (self.before, self.after) if s is not None]

    @property
    def wordings(self):
        """The query text and its four paraphrases."""
        return (self.text, *self.paraphrases)

    @classmethod
    def from_states(cls, before: Optional[str], after: Optional[str], text: Optional[str] = None) -> "Query":
        """A free-form query, e.g. Query.from_states("vegetation", "solar farm")."""
        if before is None and after is None:
            raise ValueError("a query needs at least one state")
        kind = "addition" if before is None else "reduction" if after is None else "transition"
        key = (f"{after}_added" if kind == "addition" else f"{before}_reduced" if kind == "reduction"
               else f"{before}_to_{after}").replace(" ", "_")
        return cls(key=key, kind=kind, text=text or key.replace("_", " "), before=before, after=after)


def _asset(name: str) -> str:
    return resources.files("changescan.assets").joinpath(name).read_text()


def load_queries(dataset: str) -> list[Query]:
    """The evaluated queries of 'fcearth' (32) or 'fcprague' (42), in the paper's order."""
    data = json.loads(_asset(f"queries_{dataset}.json"))
    out = []
    for q in data["queries"]:
        assert q["kind"] in KINDS, q
        out.append(Query(key=q["key"], kind=q["kind"], text=q["text"], before=q["states"][0], after=q["states"][1],
                         groups=tuple(q["groups"]), paraphrases=tuple(q["paraphrases"])))
    return out


def load_label_groups(dataset: str) -> dict[str, set[str]]:
    """Label group -> annotation labels that belong to it (defines which tracks fit a query)."""
    return {g: {w.strip().lower() for w in ws} for g, ws in json.loads(_asset(f"label_groups_{dataset}.json"))["groups"].items()}


def load_corpus(path: Optional[str] = None) -> list[str]:
    """The 1,000-term centering corpus (column 'term'), in file order; duplicates are kept, as in the paper's runs."""
    text = open(path).read() if path else _asset("corpus_1000.csv")
    return [r["term"].strip() for r in csv.DictReader(text.splitlines()) if r["term"].strip()]
