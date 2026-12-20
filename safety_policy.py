"""Fail-closed membership, authorization, and Test-access controls for AraStance."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
from contextvars import ContextVar
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping


PROJECT_ROOT = Path(__file__).resolve().parent
POLICY_VERSION = "automated-group-exclusion-v1"
POLICY_DIR = PROJECT_ROOT / "results" / "automated_conflict_policy_20261219T235622Z" / "deliverables"
AUTHORIZATION_REGISTRY = PROJECT_ROOT / "safety" / "authorization_registry.json"
LOCK_DIR = Path(tempfile.gettempdir()) / "arastance-safety-locks" / hashlib.sha256(
    str(PROJECT_ROOT).encode("utf-8")
).hexdigest()

SOURCE_FILES = {
    "train": ("data/raw/arastance_train.csv", "6517c57b701d0df9d2800b8d275ac5fcedac323798c1632322062649670c582b"),
    "development": ("data/raw/arastance_valid.csv", "e4cd1b2c7ee96e3ed87810949e28d63186321075a5e7c0eff3254ab171865f67"),
}
ARTIFACT_HASHES = {
    "conflict_exclusion_manifest.json": "348790f82da1f393079a53a6ae060c4d92718c231f36c85ee566697a64548719",
    "primary_subset_membership.csv": "01f364bf740710269fa28d0aacb9767d4fde87d0539d4bf6599abd7298cc41c2",
    "development_partition_membership.csv": "cb288983ec1139cb9aafdeb4e442e08f59d8457db96197381307e45c26a44e54",
    "class_distribution.csv": "b95c6bb5ef5c82b021dfc4e867b8cd1086e60718a209d4420b507f64c7fcd82b",
    "leakage_verification.json": "a984fb9efd7b5ff0892d2c2b614a40310eb281da5134a5e9f121eecb073f5fd8",
    "reproducibility.json": "0d83ca82babd90a695a09cbebb84488f426dfefc08c3a92461a6bee83dd73d51",
}
AUTHORIZABLE_MODES = frozenset({
    "MODEL_TRAINING",
    "DEVELOPMENT_SELECTION",
    "DEVELOPMENT_COMPARISON",
    "MODEL_INFERENCE",
})
AUTHORIZATION_DATA_SCOPES = {
    "MODEL_TRAINING": ("train", "development"),
    "DEVELOPMENT_SELECTION": ("development/historical_validation",),
    "DEVELOPMENT_COMPARISON": ("development/historical_comparison_component",),
    "MODEL_INFERENCE": ("approved_checkpoint", "user_input_non_dataset"),
}
REGISTRY_SCHEMA_VERSION = 2
ALLOWED_DECISIONS = {
    "train": frozenset({"train_included", "conflict_excluded"}),
    "development": frozenset({
        "conflict_excluded",
        "development_train_text_overlap_excluded",
        "development_same_label_duplicate_nonrepresentative",
        "development_evaluation_included",
    }),
}
_AUGMENTATION_FIELDS = frozenset({
    "augmented_from",
    "augmentation_ops",
    "augmentation_parent",
    "derived_from",
    "is_augmented",
})
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,119}$")
_OPERATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}$")
_ACTIVE_AUTHORIZATION: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "arastance_active_authorization", default=None,
)


class SafetyViolation(RuntimeError):
    """Raised when an execution path violates the central safety policy."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_utc(value: object, field: str) -> datetime:
    if not isinstance(value, str):
        raise SafetyViolation(f"Authorization field {field!r} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SafetyViolation(f"Authorization field {field!r} is not valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SafetyViolation(f"Authorization field {field!r} must include a UTC offset")
    return parsed.astimezone(timezone.utc)


class SafetyPolicy:
    """Validated policy bundle. Custom paths are intended for isolated synthetic tests."""

    def __init__(
        self,
        *,
        project_root: Path = PROJECT_ROOT,
        policy_dir: Path = POLICY_DIR,
        authorization_registry: Path = AUTHORIZATION_REGISTRY,
        lock_dir: Path | None = None,
        source_files: Mapping[str, tuple[str, str]] = SOURCE_FILES,
        artifact_hashes: Mapping[str, str] = ARTIFACT_HASHES,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.policy_dir = Path(policy_dir).resolve()
        self.authorization_registry = Path(authorization_registry).resolve()
        self.lock_dir = Path(lock_dir or LOCK_DIR).resolve()
        self.source_files = dict(source_files)
        self.artifact_hashes = dict(artifact_hashes)

    def _verify_artifacts(self) -> None:
        for filename, expected in self.artifact_hashes.items():
            path = self.policy_dir / filename
            if not path.is_file():
                raise SafetyViolation(f"Required policy artifact is missing: {filename}")
            actual = _sha256(path)
            if actual != expected:
                raise SafetyViolation(f"Policy artifact fingerprint mismatch: {filename}")

    def _read_membership(self) -> tuple[dict[tuple[str, int], dict[str, str]], dict]:
        membership_path = self.policy_dir / "primary_subset_membership.csv"
        dev_path = self.policy_dir / "development_partition_membership.csv"
        manifest_path = self.policy_dir / "conflict_exclusion_manifest.json"
        with membership_path.open(encoding="utf-8-sig", newline="") as stream:
            membership_rows = list(csv.DictReader(stream))
        with dev_path.open(encoding="utf-8-sig", newline="") as stream:
            development_rows = list(csv.DictReader(stream))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        required_membership_fields = {
            "split", "sample_id", "csv_row", "group_id", "original_label", "decision",
        }
        if not membership_rows or not required_membership_fields.issubset(membership_rows[0]):
            raise SafetyViolation("Primary membership schema is incomplete")
        required_dev_fields = {
            "partition", "split", "sample_id", "csv_row", "group_id", "original_label",
        }
        if not development_rows or not required_dev_fields.issubset(development_rows[0]):
            raise SafetyViolation("Development partition schema is incomplete")

        membership: dict[tuple[str, int], dict[str, str]] = {}
        for row in membership_rows:
            split = row["split"]
            if split not in self.source_files:
                raise SafetyViolation(f"Membership contains an unsupported split: {split}")
            try:
                csv_row = int(row["csv_row"])
            except (TypeError, ValueError) as exc:
                raise SafetyViolation("Membership contains an invalid CSV row number") from exc
            key = (split, csv_row)
            if key in membership:
                raise SafetyViolation(f"Duplicate primary membership reference: {key}")
            if row["decision"] not in ALLOWED_DECISIONS[split]:
                raise SafetyViolation(f"Unknown membership decision for {split}: {row['decision']}")
            membership[key] = row

        conflict_references: set[tuple[str, int]] = set()
        conflict_groups = manifest.get("conflicting_groups")
        if not isinstance(conflict_groups, list) or not conflict_groups:
            raise SafetyViolation("Conflict manifest has no groups")
        for group in conflict_groups:
            if group.get("replacement_label") is not None:
                raise SafetyViolation("Conflict manifest contains a fabricated replacement label")
            for record in group.get("records", []):
                key = (record.get("split"), int(record.get("csv_row", -1)))
                if key in conflict_references:
                    raise SafetyViolation(f"Duplicate conflict-manifest reference: {key}")
                conflict_references.add(key)
                member = membership.get(key)
                if member is None or member["decision"] != "conflict_excluded":
                    raise SafetyViolation(f"Conflict group is not excluded as a whole: {key}")
                if member["group_id"] != group.get("group_id"):
                    raise SafetyViolation(f"Conflict group identity mismatch: {key}")

        excluded = {
            key for key, row in membership.items() if row["decision"] == "conflict_excluded"
        }
        if excluded != conflict_references:
            raise SafetyViolation("Conflict exclusions do not reconcile with the manifest")
        if manifest.get("human_adjudication_performed") is not False:
            raise SafetyViolation("Policy manifest does not confirm zero human adjudication")
        if manifest.get("records_modified") is not False or manifest.get("test_accessed") is not False:
            raise SafetyViolation("Policy manifest reports a forbidden source edit or Test access")

        development_membership = {
            key: row for key, row in membership.items()
            if key[0] == "development" and row["decision"] == "development_evaluation_included"
        }
        development_partitions: dict[tuple[str, int], dict[str, str]] = {}
        for row in development_rows:
            key = (row["split"], int(row["csv_row"]))
            if key in development_partitions:
                raise SafetyViolation(f"Duplicate Development partition reference: {key}")
            member = development_membership.get(key)
            if member is None:
                raise SafetyViolation(f"Partition contains a non-primary Development row: {key}")
            if (row["sample_id"] != member["sample_id"]
                    or row["group_id"] != member["group_id"]
                    or row["original_label"] != member["original_label"]):
                raise SafetyViolation(f"Development partition identity mismatch: {key}")
            if row["partition"] not in {
                "historical_validation", "historical_comparison_component",
            }:
                raise SafetyViolation(f"Unknown fixed Development partition: {row['partition']}")
            development_partitions[key] = row
        if development_partitions.keys() != development_membership.keys():
            raise SafetyViolation("Development membership is not fully partitioned")
        if len({row["partition"] for row in development_partitions.values()}) != 2:
            raise SafetyViolation("Both fixed Development partitions are required")

        train_groups = {
            row["group_id"] for key, row in membership.items()
            if key[0] == "train" and row["decision"] == "train_included"
        }
        development_groups = {
            row["group_id"] for key, row in development_membership.items()
        }
        if train_groups & development_groups:
            raise SafetyViolation("A retained group appears in Train and Development")
        return membership, {
            "manifest": manifest,
            "development_partitions": development_partitions,
        }

    def _read_source_rows(self, split: str) -> list[dict[str, str]]:
        relative, expected_hash = self.source_files[split]
        path = self.project_root / Path(relative)
        if not path.is_file():
            raise SafetyViolation(f"Required source file is missing: {relative}")
        if _sha256(path) != expected_hash:
            raise SafetyViolation(f"Source fingerprint mismatch: {relative}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["id", "claim", "article", "stance"]:
                raise SafetyViolation(f"Unexpected source schema: {relative}")
            rows = []
            legacy_split = "validation" if split == "development" else split
            for csv_row, raw in enumerate(reader, 2):
                rows.append({
                    **raw,
                    "source_row": f"{legacy_split}:{csv_row}",
                    "source_split": legacy_split,
                    "policy_split": split,
                    "csv_row": str(csv_row),
                })
        expected_references = {
            key for key in self._membership_reference_keys()
            if key[0] == split
        }
        actual_references = {(split, int(row["csv_row"])) for row in rows}
        if actual_references != expected_references:
            raise SafetyViolation(f"Source rows do not exactly reconcile with membership: {relative}")
        return rows

    def _membership_reference_keys(self) -> set[tuple[str, int]]:
        membership_path = self.policy_dir / "primary_subset_membership.csv"
        with membership_path.open(encoding="utf-8-sig", newline="") as stream:
            return {
                (row["split"], int(row["csv_row"]))
                for row in csv.DictReader(stream)
            }

    def load_primary_rows(
        self, split: str, *, partition: str | None = None,
    ) -> list[dict[str, str]]:
        if split == "test":
            deny_test_access("AraStance primary data loader")
        if split not in self.source_files:
            raise SafetyViolation(f"Unsupported supervised split: {split}")
        allowed_partitions = {
            "historical_validation",
            "historical_comparison_component",
        }
        if split == "train" and partition is not None:
            raise SafetyViolation("Train rows do not accept a Development partition")
        if split == "development" and partition is not None and partition not in allowed_partitions:
            raise SafetyViolation(f"Unsupported fixed Development partition: {partition}")
        self._verify_artifacts()
        membership, metadata = self._read_membership()
        source_rows = self._read_source_rows(split)
        result = []
        seen: set[tuple[str, int]] = set()
        for row in source_rows:
            key = (split, int(row["csv_row"]))
            member = membership.get(key)
            if member is None:
                raise SafetyViolation(f"Source row has no centralized membership: {key}")
            if member["sample_id"] != row["id"] or member["original_label"] != row["stance"]:
                raise SafetyViolation(f"Source row identity/label mismatch: {key}")
            row["group_id"] = member["group_id"]
            row["membership_decision"] = member["decision"]
            if split == "train":
                include = member["decision"] == "train_included"
                row["policy_partition"] = "train"
            else:
                include = member["decision"] == "development_evaluation_included"
                partition_row = metadata["development_partitions"].get(key)
                if include and partition_row is None:
                    raise SafetyViolation(f"Retained Development row lacks a fixed partition: {key}")
                row["policy_partition"] = partition_row["partition"] if partition_row else ""
                if partition is not None and row["policy_partition"] != partition:
                    include = False
            if include:
                seen.add(key)
                result.append(row)
        expected = {
            key for key, member in membership.items()
            if key[0] == split and (
                (
                    member["decision"] == "train_included"
                    if split == "train"
                    else member["decision"] == "development_evaluation_included"
                    and (partition is None
                         or metadata["development_partitions"][key]["partition"] == partition)
                )
            )
        }
        if seen != expected:
            raise SafetyViolation(f"Loaded rows do not exactly match approved membership for {split}")
        return result

    def load_membership_rows(self, split: str) -> list[dict[str, str]]:
        if split == "test":
            deny_test_access("membership loader")
        if split not in self.source_files:
            raise SafetyViolation(f"Unsupported membership split: {split}")
        self._verify_artifacts()
        membership, _ = self._read_membership()
        return [
            dict(row) for (row_split, _), row in sorted(membership.items())
            if row_split == split
        ]

    def validate_primary_rows(
        self,
        rows: list[Mapping[str, Any]],
        split: str,
        *,
        partition: str | None = None,
        require_complete: bool = False,
    ) -> None:
        expected_rows = self.load_primary_rows(split, partition=partition)
        allowed = {row["source_row"]: row for row in expected_rows}
        seen: set[str] = set()
        for row in rows:
            if _AUGMENTATION_FIELDS.intersection(row):
                raise SafetyViolation("Unverified or derived augmentation is not eligible for training")
            if row.get("is_augmented") is True:
                raise SafetyViolation("Augmented rows are not eligible for training")
            source_row = row.get("source_row")
            if not isinstance(source_row, str) or source_row not in allowed:
                raise SafetyViolation("Training row lacks an approved source membership reference")
            if source_row in seen:
                raise SafetyViolation(f"Duplicate source row would create implicit augmentation: {source_row}")
            seen.add(source_row)
            reference = allowed[source_row]
            for field in ("id", "claim", "article", "stance", "group_id", "source_split"):
                if row.get(field) != reference.get(field):
                    raise SafetyViolation(f"Training row differs from approved source field: {field}")
        if require_complete and seen != allowed.keys():
            raise SafetyViolation("Training/evaluation rows are not the complete approved subset")

    def _matching_authorization(
        self, mode: str, run_id: str, operation_id: str, now: datetime,
    ) -> dict[str, Any]:
        if mode == "TEST_EVALUATION":
            deny_test_access("authorization request")
        if not isinstance(mode, str) or mode not in AUTHORIZABLE_MODES:
            raise SafetyViolation(f"Execution mode is not authorizable: {mode}")
        if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
            raise SafetyViolation("A bounded, stable run identity is required")
        if not isinstance(operation_id, str) or not _OPERATION_ID_RE.fullmatch(operation_id):
            raise SafetyViolation("A bounded, stable operation identity is required")
        self._verify_artifacts()
        self._read_membership()
        if not self.authorization_registry.is_file():
            raise SafetyViolation("Central authorization registry is missing")
        registry = json.loads(self.authorization_registry.read_text(encoding="utf-8"))
        if not isinstance(registry, dict) or registry.get("policy_version") != POLICY_VERSION:
            raise SafetyViolation("Central authorization registry is invalid or stale")
        active = registry.get("active_authorizations")
        if not isinstance(active, list):
            raise SafetyViolation("Central authorization registry is invalid or stale")
        if registry.get("schema_version") == 1 and not active:
            raise SafetyViolation("No unique central authorization exists for this run")
        revoked = registry.get("revoked_authorization_ids")
        if (registry.get("schema_version") != REGISTRY_SCHEMA_VERSION
                or not isinstance(revoked, list)
                or any(not isinstance(item, str) or not item.strip() for item in revoked)
                or len(revoked) != len(set(revoked))):
            raise SafetyViolation("Central authorization registry is invalid or stale")
        revoked_ids = set(revoked)
        authorization_ids: set[str] = set()
        operation_keys: set[tuple[str, str, str]] = set()
        for grant in active:
            if not isinstance(grant, dict):
                raise SafetyViolation("Central authorization registry contains an invalid grant")
            authorization_id = grant.get("authorization_id")
            grant_mode = grant.get("mode")
            grant_run_id = grant.get("run_id")
            grant_operation = grant.get("operation_id")
            grant_scope = grant.get("data_scope")
            if (not isinstance(authorization_id, str) or not authorization_id.strip()
                    or authorization_id in authorization_ids):
                raise SafetyViolation("Central authorization IDs must be unique and nonempty")
            authorization_ids.add(authorization_id)
            if authorization_id in revoked_ids:
                raise SafetyViolation("A revoked authorization remains active")
            if (not isinstance(grant_mode, str)
                    or grant_mode not in AUTHORIZABLE_MODES
                    or not isinstance(grant_run_id, str)
                    or not _RUN_ID_RE.fullmatch(grant_run_id)
                    or not isinstance(grant_operation, str)
                    or not _OPERATION_ID_RE.fullmatch(grant_operation)
                    or grant_scope != list(AUTHORIZATION_DATA_SCOPES[grant_mode])):
                raise SafetyViolation("Central authorization operation or data scope is invalid")
            operation_key = (grant_mode, grant_run_id, grant_operation)
            if operation_key in operation_keys:
                raise SafetyViolation("Central authorization contains a duplicate operation grant")
            operation_keys.add(operation_key)
        matches = [
            grant for grant in active
            if (grant["run_id"] == run_id
                and grant["mode"] == mode
                and grant["operation_id"] == operation_id)
        ]
        if len(matches) != 1:
            raise SafetyViolation("No unique central authorization exists for this run")
        grant = matches[0]
        if grant["authorization_id"] in revoked_ids:
            raise SafetyViolation("Central authorization has been revoked")
        if grant.get("data_scope") != list(AUTHORIZATION_DATA_SCOPES[mode]):
            raise SafetyViolation("Central authorization data scope does not match the operation")
        issued = _parse_utc(grant.get("issued_at_utc"), "issued_at_utc")
        expires = _parse_utc(grant.get("expires_at_utc"), "expires_at_utc")
        if issued > now + timedelta(seconds=30) or expires <= now or expires <= issued:
            raise SafetyViolation("Central authorization is not currently valid")
        if expires - issued > timedelta(hours=4):
            raise SafetyViolation("Central authorization exceeds the four-hour maximum")
        if grant.get("policy_version") != POLICY_VERSION:
            raise SafetyViolation("Central authorization references a stale policy")
        if grant.get("test_access") is not False:
            raise SafetyViolation("Central authorization must explicitly deny Test access")
        if not isinstance(grant.get("authorization_id"), str) or not grant["authorization_id"].strip():
            raise SafetyViolation("Central authorization lacks a stable authorization ID")
        if not isinstance(grant.get("reason"), str) or not grant["reason"].strip():
            raise SafetyViolation("Central authorization lacks a recorded purpose")
        expected_hashes = {
            **{name: _sha256(self.project_root / relative)
               for name, (relative, _) in self.source_files.items()},
            **{name: _sha256(self.policy_dir / name) for name in self.artifact_hashes},
        }
        if grant.get("input_sha256") != expected_hashes:
            raise SafetyViolation("Central authorization input fingerprints are stale")
        return grant

    @contextmanager
    def authorized_run(
        self, mode: str, *, run_id: str, operation_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        if operation_id is None:
            operation_id = run_id
        now = datetime.now(timezone.utc)
        grant = self._matching_authorization(mode, run_id, operation_id, now)
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.lock_dir / f"{run_id}.lock"
        data_scope = list(AUTHORIZATION_DATA_SCOPES[mode])
        lock_payload = {
            "run_id": run_id,
            "mode": mode,
            "operation_id": operation_id,
            "data_scope": data_scope,
            "authorization_id": grant["authorization_id"],
            "policy_version": POLICY_VERSION,
            "pid": os.getpid(),
            "started_at_utc": now.isoformat(),
        }
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise SafetyViolation(f"Run is already active or has a stale lock: {run_id}") from exc
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(lock_payload, stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            token = _ACTIVE_AUTHORIZATION.set(lock_payload)
            try:
                yield dict(lock_payload)
            finally:
                _ACTIVE_AUTHORIZATION.reset(token)
        finally:
            if not lock_path.is_file():
                raise SafetyViolation(f"Run lock disappeared before completion: {run_id}")
            current = json.loads(lock_path.read_text(encoding="utf-8"))
            if current != lock_payload:
                raise SafetyViolation(f"Run lock ownership changed before completion: {run_id}")
            lock_path.unlink()


def deny_test_access(operation: str = "data access") -> None:
    """Test is permanently denied through this policy integration."""
    raise SafetyViolation(f"Test access is denied: {operation}")


def deny_unverified_augmentation(operation: str = "training augmentation") -> None:
    """Historical augmentation lacks row-level provenance and is not reusable."""
    raise SafetyViolation(f"Unverified augmentation is denied: {operation}")


_DEFAULT_POLICY = SafetyPolicy()


def load_primary_rows(split: str, *, partition: str | None = None) -> list[dict[str, str]]:
    return _DEFAULT_POLICY.load_primary_rows(split, partition=partition)


def load_membership_rows(split: str) -> list[dict[str, str]]:
    return _DEFAULT_POLICY.load_membership_rows(split)


def validate_primary_rows(
    rows: list[Mapping[str, Any]],
    split: str,
    *,
    partition: str | None = None,
    require_complete: bool = False,
) -> None:
    _DEFAULT_POLICY.validate_primary_rows(
        rows, split, partition=partition, require_complete=require_complete
    )


def authorized_run(
    mode: str, *, run_id: str, operation_id: str | None = None,
) -> Any:
    return _DEFAULT_POLICY.authorized_run(
        mode, run_id=run_id, operation_id=operation_id,
    )


def require_authorized_context(
    mode: str, *, operation_id: str, run_id: str | None = None,
) -> Mapping[str, Any]:
    """Revalidate the active operation grant before a protected lower-level action."""
    active = _ACTIVE_AUTHORIZATION.get()
    if active is None:
        raise SafetyViolation("Protected operation requires an active authorization context")
    if (active.get("mode") != mode
            or active.get("operation_id") != operation_id
            or (run_id is not None and active.get("run_id") != run_id)):
        raise SafetyViolation("Active authorization does not cover this operation")
    current = _DEFAULT_POLICY._matching_authorization(
        mode, str(active["run_id"]), operation_id, datetime.now(timezone.utc),
    )
    if current["authorization_id"] != active.get("authorization_id"):
        raise SafetyViolation("Active authorization changed or was revoked")
    return active


def authorized_entrypoint(
    mode: str,
    *,
    run_id: Callable[..., str],
    operation_id: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap a callable in the central authorization and exclusive run lock."""
    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        resolved_operation = operation_id or (
            f"{function.__module__}:"
            + ":".join(part for part in function.__qualname__.split(".")
                       if part != "<locals>")
        )

        def guarded(*args: Any, **kwargs: Any) -> Any:
            identity = run_id(*args, **kwargs)
            with authorized_run(
                mode, run_id=identity, operation_id=resolved_operation,
            ):
                require_authorized_context(
                    mode, operation_id=resolved_operation, run_id=identity,
                )
                return function(*args, **kwargs)

        guarded.__name__ = function.__name__
        guarded.__qualname__ = function.__qualname__
        guarded.__module__ = function.__module__
        guarded.__doc__ = function.__doc__
        guarded.__annotations__ = function.__annotations__
        return guarded
    return decorate
