import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.registry.promotion import (
    PromotionRule,
    compute_primary_score,
    decide_promotion,
    load_rule,
    main,
)

RULE = PromotionRule(primary_metric="primary_score", quality_floor=0.50, min_improvement=0.01)
CHAMP = {"primary_score": 0.60, "product_macro_f1": 0.78, "issue_group_macro_f1": 0.42}


def cand(score, **extra):
    return {"primary_score": score, **extra}


def test_candidate_that_clears_all_gates_is_promoted():
    d = decide_promotion(CHAMP, cand(0.62), RULE)
    assert d.promote and d.reasons == ["all gates passed"]
    assert d.candidate_primary == 0.62 and d.champion_primary == 0.60


@pytest.mark.parametrize("score, fragment", [
    (0.605, "below the required minimum"),   # better, but not by enough
    (0.55, "below the required minimum"),    # worse than champion
    (0.60, "below the required minimum"),    # identical (re-run on same data)
])
def test_candidates_without_enough_improvement_are_rejected(score, fragment):
    d = decide_promotion(CHAMP, cand(score), RULE)
    assert not d.promote
    assert any(fragment in r for r in d.reasons)


def test_improvement_exactly_at_the_minimum_passes():
    assert decide_promotion(CHAMP, cand(0.61), RULE).promote


def test_quality_floor_blocks_even_when_champion_is_worse():
    weak_champ = {"primary_score": 0.30}
    d = decide_promotion(weak_champ, cand(0.45), RULE)
    assert not d.promote and any("quality floor" in r for r in d.reasons)


def test_first_release_needs_only_floor_and_guards():
    assert decide_promotion(None, cand(0.50), RULE).promote
    d = decide_promotion(None, cand(0.49), RULE)
    assert not d.promote and d.first_release


def test_guard_and_regression_protection():
    rule = PromotionRule("primary_score", 0.5, 0.01,
                         guards={"product_macro_f1": 0.75},
                         max_regression={"issue_group_macro_f1": 0.02})
    good = cand(0.63, product_macro_f1=0.80, issue_group_macro_f1=0.45)
    assert decide_promotion(CHAMP, good, rule).promote
    low_guard = cand(0.63, product_macro_f1=0.70, issue_group_macro_f1=0.45)
    assert any("guard failed" in r for r in decide_promotion(CHAMP, low_guard, rule).reasons)
    regress = cand(0.63, product_macro_f1=0.80, issue_group_macro_f1=0.30)
    d = decide_promotion(CHAMP, regress, rule)
    assert not d.promote and any("regression on issue_group_macro_f1" in r for r in d.reasons)


def test_lower_is_better_metric():
    rule = PromotionRule("loss", quality_floor=1.0, min_improvement=0.05, higher_is_better=False)
    assert decide_promotion({"loss": 0.80}, {"loss": 0.70}, rule).promote
    assert not decide_promotion({"loss": 0.80}, {"loss": 0.78}, rule).promote   # too small
    assert not decide_promotion({"loss": 1.50}, {"loss": 1.20}, rule).promote   # above ceiling


@pytest.mark.parametrize("bad", [{}, {"primary_score": float("nan")}, {"primary_score": None}, {"primary_score": "0.9"}])
def test_missing_or_invalid_metrics_never_promote(bad):
    d = decide_promotion(CHAMP, bad, RULE)
    assert not d.promote and "missing or not finite" in d.reasons[0]


def test_primary_score_is_mean_of_components():
    m = {"product_macro_f1": 0.8, "issue_group_macro_f1": 0.4}
    assert compute_primary_score(m) == pytest.approx(0.6)


def test_rule_file_must_be_completed_before_use(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("primary_metric: primary_score\nquality_floor: null\nmin_improvement: 0.01\n")
    with pytest.raises(ValueError, match="quality_floor"):
        load_rule(empty)
    assert load_rule(ROOT / "configs" / "promotion_rule.yaml").quality_floor is not None  # the project's rule is complete
    p = tmp_path / "rule.yaml"
    p.write_text("primary_metric: primary_score\nquality_floor: 0.5\nmin_improvement: 0.01\n")
    assert load_rule(p).quality_floor == 0.5


def test_cli_writes_decision_and_github_output(tmp_path, monkeypatch):
    rule = tmp_path / "rule.yaml"
    rule.write_text("primary_metric: primary_score\nquality_floor: 0.5\nmin_improvement: 0.01\n")
    (tmp_path / "cand.json").write_text(json.dumps(cand(0.7)))
    (tmp_path / "champ.json").write_text(json.dumps(CHAMP))
    gh = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh))
    rc = main(["--candidate", str(tmp_path / "cand.json"), "--champion", str(tmp_path / "champ.json"),
               "--rule", str(rule), "--out", str(tmp_path / "decision.json")])
    assert rc == 0
    assert json.loads((tmp_path / "decision.json").read_text())["promote"] is True
    assert gh.read_text() == "promote=true\n"
