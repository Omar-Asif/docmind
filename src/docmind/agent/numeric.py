"""Numeric consistency for claims that cite calculator results.

The cross-encoder judges topical relevance, so "The bridge is about 3.82 miles long [1]"
scores low against the bare source "6.15 * 0.621371 = 3.82143165" even though it is exactly
right. For calculator-only citations the right question is simpler: does the claim state
the computed number (allowing for rounding, thousands separators and Bangla digits)?
"""

import re

from docmind.agent.sources import Source
from docmind.grounding import Claim, GroundingReport, summarize
from docmind.textutils import ascii_digits

_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
REL_TOLERANCE = 0.01  # "about 3.82" for 3.8214 is fine; 3.9 is not


def numbers_in(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _NUMBER_RE.findall(ascii_digits(text))]


def calc_result(source: Source) -> float | None:
    """The number after the last '=' of a calculator source ('6.15 * 0.62 = 3.81')."""
    found = numbers_in(source.text.rsplit("=", 1)[-1])
    return found[0] if found else None


def states_result(claim: str, results: list[float]) -> bool:
    values = numbers_in(claim)
    return any(abs(v - r) <= max(REL_TOLERANCE * abs(r), 0.005) for v in values for r in results)


def verify_calculations(report: GroundingReport, sources: list[Source]) -> GroundingReport:
    """Re-check claims that cite calculator results, by number matching.

    - Only calculator citations: the claim is supported iff it states a computed result
      (the cross-encoder verdict is replaced either way).
    - Calculator plus documents ("113 years ago [1][5]"): a stated computed result also
      counts as support, so a correct derived number is not flagged; a weak verdict without
      a matching number stays weak.
    """
    calc = {s.marker: r for s in sources if s.kind == "calc" and (r := calc_result(s)) is not None}
    claims: list[Claim] = []
    for claim in report.claims:
        results = [calc[m] for m in claim.citations if m in calc]
        if results and claim.issue in ("ok", "weak_support"):
            ok = states_result(claim.text, results)
            if all(m in calc for m in claim.citations):
                claim = claim.model_copy(
                    update={"issue": "ok" if ok else "weak_support", "support": 1.0 if ok else 0.0}
                )
            elif ok and claim.issue == "weak_support":
                claim = claim.model_copy(update={"issue": "ok", "support": 1.0})
        claims.append(claim)
    return summarize(claims)
