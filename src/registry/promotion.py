"""Promotion rule: decide whether a candidate model replaces the champion.

The decision is a pure function of metrics already computed on the SAME held-out
observations for both models, so it is deterministic and easy to unit test.

Rules, all of which must hold to promote:
  1. every metric the rule needs is present and finite;
  2. quality floor: candidate primary metric is at least `quality_floor`
     (for lower-is-better metrics it is a ceiling: at most `quality_floor`);
  3. guards: each guarded metric is at least its minimum;
  4. minimum improvement: candidate beats the champion's primary metric by at
     least `min_improvement` (absolute, in the metric's own direction);
  5. no regression: for each metric in `max_regression`, the candidate may not
     fall more than the allowed amount below the champion.
With no champion (first release) rules 1-3 apply.

CLI (for the CT workflow):
    python -m src.registry.promotion --candidate cand.json [--champion champ.json] \
        --rule configs/promotion_rule.yaml --out decision.json
Each metrics file is a flat JSON object. Writes promote=true|false to
$GITHUB_OUTPUT when that variable is set.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Optional

import yaml

EPS = 1e-12
DEFAULT_PRIMARY_COMPONENTS = ("product_macro_f1", "issue_group_macro_f1")


@dataclass(frozen=True)
class PromotionRule:
    primary_metric: str
    quality_floor: float
    min_improvement: float
    higher_is_better: bool = True
    guards: Mapping[str, float] = field(default_factory=dict)         # metric -> minimum value
    max_regression: Mapping[str, float] = field(default_factory=dict)  # metric -> allowed drop vs champion


@dataclass
class PromotionDecision:
    promote: bool
    reasons: list
    primary_metric: str
    candidate_primary: Optional[float]
    champion_primary: Optional[float]
    first_release: bool

    def to_dict(self) -> dict:
        return asdict(self)


def compute_primary_score(metrics: Mapping[str, float], components=DEFAULT_PRIMARY_COMPONENTS) -> float:
    """Mean of the component metrics (default: Product macro-F1 and Issue-group macro-F1)."""
    values = [metrics[c] for c in components]
    return sum(values) / len(values)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def decide_promotion(
    champion: Optional[Mapping[str, float]],
    candidate: Mapping[str, float],
    rule: PromotionRule,
) -> PromotionDecision:
    reasons: list = []
    first = champion is None
    needed = {rule.primary_metric, *rule.guards, *rule.max_regression}

    def result(promote, cand_p=None, champ_p=None):
        return PromotionDecision(promote, reasons, rule.primary_metric, cand_p, champ_p, first)

    # 1. required, finite metrics
    problems = [f"candidate metric '{m}' missing or not finite" for m in sorted(needed) if not _finite(candidate.get(m))]
    if not first:
        problems += [
            f"champion metric '{m}' missing or not finite"
            for m in sorted(needed) if m != "" and not _finite(champion.get(m))
        ]
    if problems:
        reasons.extend(problems)
        return result(False)

    cand_p = float(candidate[rule.primary_metric])
    champ_p = None if first else float(champion[rule.primary_metric])
    ok = True

    # 2. quality floor / ceiling
    if rule.higher_is_better:
        if cand_p + EPS < rule.quality_floor:
            ok = False
            reasons.append(f"below quality floor: {cand_p:.4f} < {rule.quality_floor:.4f}")
    else:
        if cand_p - EPS > rule.quality_floor:
            ok = False
            reasons.append(f"above quality ceiling: {cand_p:.4f} > {rule.quality_floor:.4f}")

    # 3. guards (higher-is-better minimums)
    for metric, minimum in rule.guards.items():
        if float(candidate[metric]) + EPS < minimum:
            ok = False
            reasons.append(f"guard failed: {metric} {float(candidate[metric]):.4f} < {minimum:.4f}")

    if not first:
        # 4. minimum improvement in the metric's own direction
        gain = (cand_p - champ_p) if rule.higher_is_better else (champ_p - cand_p)
        if gain + EPS < rule.min_improvement:
            ok = False
            reasons.append(
                f"improvement {gain:+.4f} is below the required minimum {rule.min_improvement:.4f}"
            )
        # 5. no regression on protected metrics
        for metric, allowed in rule.max_regression.items():
            drop = float(champion[metric]) - float(candidate[metric])
            if drop - EPS > allowed:
                ok = False
                reasons.append(f"regression on {metric}: dropped {drop:.4f} (allowed {allowed:.4f})")

    if ok:
        reasons.append("first release: gates passed" if first else "all gates passed")
    return result(ok, cand_p, champ_p)


def load_rule(path) -> PromotionRule:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    for key in ("primary_metric", "quality_floor", "min_improvement"):
        if raw.get(key) is None:
            raise ValueError(
                f"{path}: '{key}' is not set. Define it from baseline VALIDATION results "
                "before any holdout evaluation."
            )
    return PromotionRule(
        primary_metric=raw["primary_metric"],
        quality_floor=float(raw["quality_floor"]),
        min_improvement=float(raw["min_improvement"]),
        higher_is_better=bool(raw.get("higher_is_better", True)),
        guards=dict(raw.get("guards") or {}),
        max_regression=dict(raw.get("max_regression") or {}),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--champion", help="omit for the first release")
    ap.add_argument("--rule", default="configs/promotion_rule.yaml")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    champion = json.loads(Path(args.champion).read_text(encoding="utf-8")) if args.champion else None
    decision = decide_promotion(champion, candidate, load_rule(args.rule))

    text = json.dumps(decision.to_dict(), indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        with open(gh, "a", encoding="utf-8") as fh:
            fh.write(f"promote={'true' if decision.promote else 'false'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
