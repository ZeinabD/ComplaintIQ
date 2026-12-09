"""Model-registry operations for the "champion" alias (used by the CT workflow).

    python -m src.registry.registry_ops version  --alias champion      # prints version or "none"
    python -m src.registry.registry_ops info     --alias champion      # version + dataset version it was trained on
    python -m src.registry.registry_ops promote  --version 7           # candidate -> champion
    python -m src.registry.registry_ops rollback  # restore previous champion once

Aliases used: "candidate" (latest trained model), "champion" (served by the app),
"previous_champion" (what to return to on rollback). Functions take an MlflowClient so they
can be tested with a fake. Credentials come from the environment, never from arguments.
"""
from __future__ import annotations

import argparse
import os

DEFAULT_NAME = "complaintiq-model"
CHAMPION, PREVIOUS, CANDIDATE = "champion", "previous_champion", "candidate"


def _is_not_found(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        getattr(exc, "error_code", "") == "RESOURCE_DOES_NOT_EXIST"
        or "not found" in text or "does not exist" in text
    )


def get_alias_version(client, name: str, alias: str) -> str | None:
    """Version the alias points to, or None when the alias is not set.

    Servers disagree about how to say "no such alias": the local store raises
    RESOURCE_DOES_NOT_EXIST, DagsHub answers INVALID_PARAMETER_VALUE with no message. In
    both cases the registered model's own alias list decides, so a real error (bad
    credentials, no network) is never mistaken for "no champion yet".
    """
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except Exception as exc:
        code = getattr(exc, "error_code", "")
        if not (_is_not_found(exc) or code == "INVALID_PARAMETER_VALUE"):
            raise
    try:
        aliases = dict(client.get_registered_model(name).aliases or {})
    except Exception as exc:
        if _is_not_found(exc):
            return None  # the model itself does not exist yet
        raise
    return str(aliases[alias]) if alias in aliases else None


def get_dataset_version(client, name: str, version: str) -> str | None:
    """The dataset version the model version was trained on (recorded by the training run)."""
    run = client.get_run(client.get_model_version(name, str(version)).run_id)
    return run.data.tags.get("dataset_version") or run.data.params.get("dataset_version")


def promote(client, name: str, version: str) -> str | None:
    """Point "champion" at `version`; remember the old champion as "previous_champion"."""
    version = str(version)
    current = get_alias_version(client, name, CHAMPION)
    if current == version:
        return current
    client.get_model_version(name, version)  # fails loudly if the version does not exist
    if current is not None:
        client.set_registered_model_alias(name, PREVIOUS, current)
        client.set_model_version_tag(name, version, "promoted_over", current)
    client.set_registered_model_alias(name, CHAMPION, version)
    return current



def rollback(client, name: str) -> tuple:
    """Restore the previous champion once, then consume the rollback alias."""
    current = get_alias_version(client, name, CHAMPION)

    if current is None:
        raise RuntimeError("No champion alias exists.")

    previous = get_alias_version(client, name, PREVIOUS)

    # No older champion is available: safely keep serving the current one.
    if previous is None:
        raise RuntimeError(
            f"No previous champion exists. Rollback refused. "
            f"Current champion remains at version {current}."
        )

    # Validate the target before modifying aliases.
    client.get_model_version(name, previous)

    # Recover safely if an earlier rollback changed champion
    # but failed while deleting the previous alias.
    if previous == current:
        client.delete_registered_model_alias(name, PREVIOUS)
        return current, current

    client.set_registered_model_alias(name, CHAMPION, previous)
    client.delete_registered_model_alias(name, PREVIOUS)

    return previous, current



def _github_output(**values):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in values.items())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=DEFAULT_NAME)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("version")
    v.add_argument("--alias", default=CHAMPION)
    i = sub.add_parser("info")
    i.add_argument("--alias", default=CHAMPION)
    p = sub.add_parser("promote")
    p.add_argument("--version", required=True)
    sub.add_parser("rollback")
    args = ap.parse_args(argv)

    from mlflow import MlflowClient

    from src.tracking.mlflow_config import configure_mlflow

    configure_mlflow()
    client = MlflowClient()

    if args.cmd == "version":
        found = get_alias_version(client, args.name, args.alias)
        print(found or "none")
        _github_output(**{f"{args.alias}_version": found or "", f"has_{args.alias}": "true" if found else "false"})
    elif args.cmd == "info":
        found = get_alias_version(client, args.name, args.alias)
        data_version = get_dataset_version(client, args.name, found) if found else None
        print(f"{found or 'none'} {data_version or ''}".strip())
        _github_output(**{
            f"{args.alias}_version": found or "", f"has_{args.alias}": "true" if found else "false",
            f"{args.alias}_dataset_version": data_version or "",
        })
    elif args.cmd == "promote":
        old = promote(client, args.name, args.version)
        print(f"champion: {old or 'none'} -> {args.version}")
        _github_output(champion_before=old or "", champion_after=args.version)
    else:
        new, old = rollback(client, args.name)

        if new == old:
            print(
                f"No version change. Champion remains at version {new}; "
                "a stale previous_champion alias was cleared."
            )
        else:
            print(f"Rolled back: champion {old} -> {new}")

        _github_output(champion_before=old, champion_after=new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
