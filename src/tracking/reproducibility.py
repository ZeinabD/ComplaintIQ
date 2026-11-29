"""Reproducibility metadata for MLflow runs.

The course requires every run to record the Git commit SHA, the dataset version and
the DVC identifier. Call once inside `with mlflow.start_run():`

    import mlflow
    from src.tracking.reproducibility import log_reproducibility
    log_reproducibility(mlflow, dataset_version="v2")

`mlflow` is passed in (not imported here) so the helper can be unit tested.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml


def git_sha(repo_root=".") -> str | None:
    """HEAD commit SHA; falls back to $GITHUB_SHA (set inside GitHub Actions)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("GITHUB_SHA")


def git_is_dirty(repo_root=".") -> bool | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        )
        return bool(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def _collect_outs(doc, found):
    if not isinstance(doc, dict):
        return
    for out in doc.get("outs") or []:
        if isinstance(out, dict) and out.get("path") and out.get("md5"):
            found[out["path"]] = out["md5"]


SKIP_DIRS = {".git", ".dvc", ".venv", "venv", "env", "node_modules", "mlartifacts", "__pycache__", ".pytest_cache"}


def _iter_pointer_files(root: Path):
    """*.dvc pointer FILES under root. Skips the `.dvc` config folder (its name also matches
    the pattern, but it is a directory) and large folders that never hold pointers."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if name.endswith(".dvc"):
                yield Path(dirpath) / name


def read_dvc_hashes(repo_root=".") -> dict:
    """{tracked path: md5} from dvc.lock and every *.dvc file (directory hashes end in .dir)."""
    root = Path(repo_root)
    found: dict = {}
    lock = root / "dvc.lock"
    if lock.exists():
        doc = yaml.safe_load(lock.read_text(encoding="utf-8")) or {}
        for stage in (doc.get("stages") or {}).values():
            _collect_outs(stage, found)
    for pointer in _iter_pointer_files(root):
        parent = pointer.parent.relative_to(root)
        local: dict = {}
        _collect_outs(yaml.safe_load(pointer.read_text(encoding="utf-8")) or {}, local)
        for path, md5 in local.items():
            found[str(parent / path).replace("\\", "/") if str(parent) != "." else path] = md5
    return found


def read_dvc_hashes_at_ref(ref: str, repo_root=".") -> dict:
    """{tracked path: md5} from dvc.lock as it was at a Git ref (for example the tag dataset-v1)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{ref}:dvc.lock"],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return {}
    found: dict = {}
    doc = yaml.safe_load(out.stdout) or {}
    for stage in (doc.get("stages") or {}).values():
        _collect_outs(stage, found)
    return found


def git_sha_at_ref(ref: str, repo_root=".") -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-list", "-n", "1", ref],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def log_reproducibility(mlflow, dataset_version: str, dvc_prefixes=("data/",), repo_root=".", extra=None) -> dict:
    """Log Git SHA, dataset version and DVC hashes as params/tags. Returns what was logged."""
    sha = git_sha(repo_root) or "unknown"
    logged = {"git_commit": sha, "dataset_version": dataset_version}
    for path, md5 in sorted(read_dvc_hashes(repo_root).items()):
        if any(path.startswith(p) for p in dvc_prefixes):
            logged[f"dvc_hash.{path}"] = md5
    logged.update(extra or {})
    for key, value in logged.items():
        mlflow.log_param(key, value)
    dirty = git_is_dirty(repo_root)
    if dirty is not None:
        mlflow.set_tag("git_dirty", str(dirty).lower())
    mlflow.set_tag("dataset_version", dataset_version)
    return logged


def log_promotion_decision(mlflow, decision, champion_version=None, candidate_version=None, new_champion_version=None):
    """Record the retrain/promotion outcome on the CT run."""
    mlflow.set_tag("promotion.decision", "promoted" if decision.promote else "retained")
    mlflow.set_tag("promotion.reason", "; ".join(decision.reasons)[:5000])
    if champion_version is not None:
        mlflow.set_tag("registry.champion_before", str(champion_version))
    if candidate_version is not None:
        mlflow.set_tag("registry.candidate_version", str(candidate_version))
    if new_champion_version is not None:
        mlflow.set_tag("registry.champion_after", str(new_champion_version))
    if decision.candidate_primary is not None:
        mlflow.log_metric("candidate_primary", decision.candidate_primary)
    if decision.champion_primary is not None:
        mlflow.log_metric("champion_primary", decision.champion_primary)
    mlflow.log_dict(decision.to_dict(), "promotion_decision.json")
