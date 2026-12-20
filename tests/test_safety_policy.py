import csv
import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from safety_policy import (
    AUTHORIZATION_DATA_SCOPES,
    POLICY_VERSION,
    SafetyPolicy,
    SafetyViolation,
    authorized_entrypoint,
    deny_test_access,
    require_authorized_context,
)


class SafetyPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.policy_dir = self.root / "policy"
        self.policy_dir.mkdir()
        self.registry = self.root / "authorization_registry.json"
        self.lock_dir = self.root / "locks"
        self.train_path = self.root / "train.csv"
        self.development_path = self.root / "development.csv"
        self._write_csv(self.train_path, [
            {"id": "0", "claim": "conflict", "article": "pair", "stance": "Agree"},
            {"id": "1", "claim": "conflict", "article": "pair", "stance": "Disagree"},
            {"id": "2", "claim": "clean train", "article": "article one", "stance": "Agree"},
            {"id": "3", "claim": "clean second", "article": "article two", "stance": "Unrelated"},
        ])
        self._write_csv(self.development_path, [
            {"id": "0", "claim": "fixed validation", "article": "dev one", "stance": "Agree"},
            {"id": "1", "claim": "fixed comparison", "article": "dev two", "stance": "Disagree"},
        ])
        self._write_csv(self.policy_dir / "primary_subset_membership.csv", [
            {"split": "train", "sample_id": "0", "csv_row": "2", "group_id": "g-conflict",
             "original_label": "Agree", "decision": "conflict_excluded"},
            {"split": "train", "sample_id": "1", "csv_row": "3", "group_id": "g-conflict",
             "original_label": "Disagree", "decision": "conflict_excluded"},
            {"split": "train", "sample_id": "2", "csv_row": "4", "group_id": "g-train",
             "original_label": "Agree", "decision": "train_included"},
            {"split": "train", "sample_id": "3", "csv_row": "5", "group_id": "g-train-2",
             "original_label": "Unrelated", "decision": "train_included"},
            {"split": "development", "sample_id": "0", "csv_row": "2", "group_id": "g-dev",
             "original_label": "Agree", "decision": "development_evaluation_included"},
            {"split": "development", "sample_id": "1", "csv_row": "3", "group_id": "g-dev-2",
             "original_label": "Disagree", "decision": "development_evaluation_included"},
        ])
        self._write_csv(self.policy_dir / "development_partition_membership.csv", [
            {"partition": "historical_validation", "split": "development", "sample_id": "0",
             "csv_row": "2", "group_id": "g-dev", "original_label": "Agree"},
            {"partition": "historical_comparison_component", "split": "development", "sample_id": "1",
             "csv_row": "3", "group_id": "g-dev-2", "original_label": "Disagree"},
        ])
        manifest = {
            "conflicting_groups": [{
                "group_id": "g-conflict",
                "contains_discuss": False,
                "replacement_label": None,
                "records": [
                    {"split": "train", "csv_row": 2},
                    {"split": "train", "csv_row": 3},
                ],
            }],
            "human_adjudication_performed": False,
            "records_modified": False,
            "test_accessed": False,
        }
        (self.policy_dir / "conflict_exclusion_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        for name, content in (
            ("class_distribution.csv", "split,subset\n"),
            ("leakage_verification.json", "{}"),
            ("reproducibility.json", "{}"),
        ):
            (self.policy_dir / name).write_text(content, encoding="utf-8")
        self.artifact_hashes = {
            path.name: self._sha256(path)
            for path in self.policy_dir.iterdir()
        }
        self.source_files = {
            "train": ("train.csv", self._sha256(self.train_path)),
            "development": ("development.csv", self._sha256(self.development_path)),
        }
        self._write_registry([])
        self.policy = self._policy()

    @staticmethod
    def _sha256(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _write_csv(path, rows):
        rows = list(rows)
        fields = list(rows[0])
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _write_registry(self, grants, revoked=()):
        self.registry.write_text(json.dumps({
            "schema_version": 2,
            "policy_version": POLICY_VERSION,
            "active_authorizations": grants,
            "revoked_authorization_ids": list(revoked),
        }), encoding="utf-8")

    def _policy(self):
        return SafetyPolicy(
            project_root=self.root,
            policy_dir=self.policy_dir,
            authorization_registry=self.registry,
            lock_dir=self.lock_dir,
            source_files=self.source_files,
            artifact_hashes=self.artifact_hashes,
        )

    def _grant(self, *, mode="MODEL_TRAINING", run_id="synthetic-run", expires=None):
        now = datetime.now(timezone.utc)
        grant = {
            "authorization_id": "synthetic-authorization",
            "run_id": run_id,
            "mode": mode,
            "operation_id": run_id,
            "data_scope": list(AUTHORIZATION_DATA_SCOPES[mode]),
            "issued_at_utc": now.isoformat(),
            "expires_at_utc": (expires or now + timedelta(hours=1)).isoformat(),
            "policy_version": POLICY_VERSION,
            "test_access": False,
            "reason": "Synthetic authorization fixture",
            "input_sha256": {
                **{name: self._sha256(self.root / relative)
                   for name, (relative, _) in self.source_files.items()},
                **{name: self._sha256(self.policy_dir / name)
                   for name in self.artifact_hashes},
            },
        }
        return grant

    def test_primary_loader_excludes_conflicts_and_keeps_fixed_dev_roles(self):
        train = self.policy.load_primary_rows("train")
        development = self.policy.load_primary_rows("development")
        validation = self.policy.load_primary_rows(
            "development", partition="historical_validation"
        )
        comparison = self.policy.load_primary_rows(
            "development", partition="historical_comparison_component"
        )

        self.assertEqual([row["id"] for row in train], ["2", "3"])
        self.assertEqual([row["source_row"] for row in validation], ["validation:2"])
        self.assertEqual([row["source_row"] for row in comparison], ["validation:3"])
        self.assertEqual(len(development), len(validation) + len(comparison))
        self.assertEqual([row["stance"] for row in train], ["Agree", "Unrelated"])

    def test_test_split_is_denied_before_any_source_lookup(self):
        with self.assertRaisesRegex(SafetyViolation, "Test access is denied"):
            self.policy.load_primary_rows("test")
        with self.assertRaisesRegex(SafetyViolation, "Test access is denied"):
            deny_test_access("synthetic test")

    def test_unknown_development_partition_is_rejected(self):
        with self.assertRaisesRegex(SafetyViolation, "Unsupported fixed Development partition"):
            self.policy.load_primary_rows("development", partition="unregistered")
        with self.assertRaisesRegex(SafetyViolation, "Train rows do not accept"):
            self.policy.load_primary_rows("train", partition="historical_validation")

    def test_augmented_and_unreferenced_rows_are_rejected(self):
        approved = self.policy.load_primary_rows("train")[0]
        augmented = {**approved, "augmented_from": approved["source_row"]}
        with self.assertRaisesRegex(SafetyViolation, "augmentation"):
            self.policy.validate_primary_rows([augmented], "train")
        unknown = {**approved, "source_row": "train:999"}
        with self.assertRaisesRegex(SafetyViolation, "approved source membership"):
            self.policy.validate_primary_rows([unknown], "train")

    def test_membership_identity_is_checked_against_source_label(self):
        path = self.policy_dir / "primary_subset_membership.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows[2]["original_label"] = "Disagree"
        self._write_csv(path, rows)
        self.artifact_hashes["primary_subset_membership.csv"] = self._sha256(path)
        self.policy = self._policy()
        with self.assertRaisesRegex(SafetyViolation, "identity/label mismatch"):
            self.policy.load_primary_rows("train")

    def test_run_requires_live_explicit_grant_and_test_is_never_authorized(self):
        with self.assertRaisesRegex(SafetyViolation, "No unique central authorization"):
            with self.policy.authorized_run("MODEL_TRAINING", run_id="synthetic-run"):
                self.fail("An empty registry must deny the run")
        with self.assertRaisesRegex(SafetyViolation, "Test access is denied"):
            with self.policy.authorized_run("TEST_EVALUATION", run_id="synthetic-run"):
                self.fail("Test must remain denied regardless of the registry")
        with self.assertRaisesRegex(SafetyViolation, "mode is not authorizable"):
            with self.policy.authorized_run([], run_id="synthetic-run"):
                self.fail("Malformed operation modes must be denied explicitly")

        expired = datetime.now(timezone.utc) - timedelta(minutes=1)
        self._write_registry([self._grant(expires=expired)])
        with self.assertRaisesRegex(SafetyViolation, "not currently valid"):
            with self.policy.authorized_run("MODEL_TRAINING", run_id="synthetic-run"):
                self.fail("An expired grant must not authorize execution")

    def test_run_lock_is_exclusive_and_released_after_completion(self):
        self._write_registry([self._grant()])
        with self.policy.authorized_run("MODEL_TRAINING", run_id="synthetic-run"):
            with self.assertRaisesRegex(SafetyViolation, "already active"):
                with self.policy.authorized_run("MODEL_TRAINING", run_id="synthetic-run"):
                    self.fail("Concurrent duplicate run must be denied")
            self.assertTrue((self.lock_dir / "synthetic-run.lock").is_file())
        self.assertFalse((self.lock_dir / "synthetic-run.lock").exists())

    def test_authorization_is_bound_to_operation_scope_and_revocation(self):
        grant = self._grant()
        grant["operation_id"] = "tests.synthetic.train"
        self._write_registry([grant])
        with self.assertRaisesRegex(SafetyViolation, "No unique central authorization"):
            with self.policy.authorized_run(
                "MODEL_TRAINING",
                run_id="synthetic-run",
                operation_id="tests.synthetic.other",
            ):
                self.fail("A different operation must not reuse this grant")

        grant["data_scope"] = ["train", "development", "test"]
        self._write_registry([grant])
        with self.assertRaisesRegex(SafetyViolation, "operation or data scope is invalid"):
            with self.policy.authorized_run(
                "MODEL_TRAINING",
                run_id="synthetic-run",
                operation_id="tests.synthetic.train",
            ):
                self.fail("A broader scope must be rejected")

        grant["data_scope"] = list(AUTHORIZATION_DATA_SCOPES["MODEL_TRAINING"])
        self._write_registry([grant], revoked=("synthetic-authorization",))
        with self.assertRaisesRegex(SafetyViolation, "remains active"):
            with self.policy.authorized_run(
                "MODEL_TRAINING",
                run_id="synthetic-run",
                operation_id="tests.synthetic.train",
            ):
                self.fail("A revoked grant must not remain active")

    def test_authorized_entrypoint_has_no_wrapped_bypass_and_revalidates_context(self):
        operation = "tests.synthetic.protected"
        grant = self._grant()
        grant["operation_id"] = operation
        self._write_registry([grant])
        calls = []

        @authorized_entrypoint(
            "MODEL_TRAINING",
            run_id=lambda: "synthetic-run",
            operation_id=operation,
        )
        def protected():
            require_authorized_context(
                "MODEL_TRAINING",
                operation_id=operation,
                run_id="synthetic-run",
            )
            calls.append("called")
            return "authorized"

        self.assertFalse(hasattr(protected, "__wrapped__"))
        with patch("safety_policy._DEFAULT_POLICY", self.policy):
            self.assertEqual(protected(), "authorized")
        self.assertEqual(calls, ["called"])
        with self.assertRaisesRegex(SafetyViolation, "active authorization context"):
            require_authorized_context(
                "MODEL_TRAINING",
                operation_id=operation,
                run_id="synthetic-run",
            )

    def test_registry_rejects_duplicate_authorization_and_operation_ids(self):
        grant = self._grant()
        duplicate = dict(grant, authorization_id="second-authorization")
        self._write_registry([grant, duplicate])
        with self.assertRaisesRegex(SafetyViolation, "duplicate operation grant"):
            with self.policy.authorized_run("MODEL_TRAINING", run_id="synthetic-run"):
                self.fail("Duplicate grants for one operation must be rejected")

        duplicate = dict(grant)
        self._write_registry([grant, duplicate])
        with self.assertRaisesRegex(SafetyViolation, "IDs must be unique"):
            with self.policy.authorized_run("MODEL_TRAINING", run_id="synthetic-run"):
                self.fail("Duplicate authorization IDs must be rejected")

    def test_legacy_registry_cannot_authorize_active_grants(self):
        grant = self._grant()
        self.registry.write_text(json.dumps({
            "schema_version": 1,
            "policy_version": POLICY_VERSION,
            "active_authorizations": [grant],
        }), encoding="utf-8")
        with self.assertRaisesRegex(SafetyViolation, "registry is invalid or stale"):
            with self.policy.authorized_run("MODEL_TRAINING", run_id="synthetic-run"):
                self.fail("Legacy grants must not authorize operations")

    def test_missing_and_malformed_membership_artifacts_fail_closed(self):
        manifest_path = self.policy_dir / "conflict_exclusion_manifest.json"
        manifest_path.unlink()
        with self.assertRaisesRegex(SafetyViolation, "Required policy artifact is missing"):
            self.policy.load_primary_rows("train")

    def test_malformed_conflict_manifest_fails_closed(self):
        manifest_path = self.policy_dir / "conflict_exclusion_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["conflicting_groups"][0]["replacement_label"] = "Agree"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.artifact_hashes["conflict_exclusion_manifest.json"] = self._sha256(manifest_path)
        self.policy = self._policy()
        with self.assertRaisesRegex(SafetyViolation, "fabricated replacement label"):
            self.policy.load_primary_rows("train")

    def test_duplicate_membership_references_fail_closed(self):
        path = self.policy_dir / "primary_subset_membership.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows.append(dict(rows[0]))
        self._write_csv(path, rows)
        self.artifact_hashes["primary_subset_membership.csv"] = self._sha256(path)
        self.policy = self._policy()
        with self.assertRaisesRegex(SafetyViolation, "Duplicate primary membership reference"):
            self.policy.load_primary_rows("train")

    def test_stale_policy_artifact_fails_closed(self):
        (self.policy_dir / "reproducibility.json").write_text('{"changed":true}', encoding="utf-8")
        with self.assertRaisesRegex(SafetyViolation, "fingerprint mismatch"):
            self.policy.load_primary_rows("train")


if __name__ == "__main__":
    unittest.main()
