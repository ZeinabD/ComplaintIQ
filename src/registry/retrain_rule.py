"""Retraining rule: does this dataset delivery need a new candidate model?

Documented rule (applied in order, first match wins):
  1. No champion yet                                    -> train (first release).
  2. Champion was trained on a different dataset version
     than the one selected                              -> train (new validated data).
  3. Champion's primary metric on the selected held-out
     data is below the quality floor                    -> train (performance drop).
  4. Otherwise                                          -> do not train; keep the champion.
If the champion exists but its metrics are missing or not finite, the rule trains (safe side).

The floor is the same `quality_floor` as the promotion rule (configs/promotion_rule.yaml).

CLI (CT workflow, after scoring the champion on the held-out data):
    python -m src.registry.retrain_rule --selected-version v2 \
        [--champion-dataset-version v1 --champion-metrics champion.json] \
        --out retrain.json
Omit the champion arguments for the first release. Writes retrain=true|false and
retrain_trigger=... to $GITHUB_OUTPUT when set.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from src.registry.promotion import PromotionRule, load_rule


@dataclass
class RetrainDecision:
    retrain: bool
    trigger: str            # first_release | new_dataset_version | performance_drop | metrics_unavailable | none
    reasons: list

    def to_dict(self) -> dict:
        return asdict(self)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def decide_retrain(
    selected_dataset_version: str,
    champion_dataset_version: str | None,
    champion_metrics: Mapping[str, float] | None,
    rule: PromotionRule,
    has_champion: bool | None = None,
) -> RetrainDecision:
    if has_champion is None:
        has_champion = champion_dataset_version is not None or champion_metrics is not None
    if not has_champion:
        return RetrainDecision(True, "first_release", ["no champion yet: train the initial release"])

    if champion_dataset_version != selected_dataset_version:
        return RetrainDecision(True, "new_dataset_version", [
            f"champion was trained on dataset '{champion_dataset_version}', selected is '{selected_dataset_version}'"
        ])

    score = None if champion_metrics is None else champion_metrics.get(rule.primary_metric)
    if not _finite(score):
        return RetrainDecision(True, "metrics_unavailable", [
            f"champion metric '{rule.primary_metric}' is missing or not finite"
        ])
    below = score + 1e-12 < rule.quality_floor if rule.higher_is_better else score - 1e-12 > rule.quality_floor
    if below:
        return RetrainDecision(True, "performance_drop", [
            f"champion {rule.primary_metric} {score:.4f} violates the quality floor {rule.quality_floor:.4f}"
        ])
    return RetrainDecision(False, "none", [
        (
            f"champion already trained on '{selected_dataset_version}' and "
            f"{rule.primary_metric} {score:.4f} meets the floor {rule.quality_floor:.4f}"
        )
    ])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selected-version", required=True)
    ap.add_argument("--champion-dataset-version", default="")
    ap.add_argument("--champion-metrics", default="")
    ap.add_argument("--rule", default="configs/promotion_rule.yaml")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    metrics = json.loads(Path(args.champion_metrics).read_text(encoding="utf-8")) if args.champion_metrics else None
    champ_version = args.champion_dataset_version or None
    decision = decide_retrain(
        args.selected_version, champ_version, metrics, load_rule(args.rule),
        has_champion=bool(champ_version or metrics is not None),
    )
    text = json.dumps(decision.to_dict(), indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        with open(gh, "a", encoding="utf-8") as fh:
            fh.write(f"retrain={'true' if decision.retrain else 'false'}\nretrain_trigger={decision.trigger}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
