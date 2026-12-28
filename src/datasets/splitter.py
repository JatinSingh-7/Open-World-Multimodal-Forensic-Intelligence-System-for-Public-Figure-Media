"""Leakage-safe dataset splitting with connected-component grouping and DF26 hard holdout lock."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from src.datasets.manifest import ManifestRecord


class DataLeakageError(RuntimeError):
    """Raised when a split violates holdout, source-video, identity, or speaker disjointness."""


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class LeakageSafeSplitter:
    """Groups source videos, identities, and speakers into single partitions and locks DF26."""

    def __init__(
        self,
        strict_holdout_datasets: set[str] | None = None,
        seed: int = 42,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        calibration_fraction_of_val: float = 0.50,
    ) -> None:
        self.strict_holdout_datasets = {
            d.lower() for d in (strict_holdout_datasets or {"df26"})
        }
        self.seed = seed
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0 (got {total}).")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.calibration_fraction_of_val = calibration_fraction_of_val

    def _build_groups(
        self,
        records: list[ManifestRecord],
        group_by_source: bool = True,
        group_by_identity: bool = True,
    ) -> list[list[int]]:
        uf = _UnionFind(len(records))
        key_to_first: dict[tuple[str, str], int] = {}
        for idx, rec in enumerate(records):
            keys: list[tuple[str, str]] = []
            if group_by_source and rec.source_video_id:
                keys.append(("source", f"{rec.dataset}:{rec.source_video_id}"))
            if group_by_identity and rec.identity_id:
                keys.append(("identity", f"{rec.dataset}:{rec.identity_id}"))
            if group_by_identity and rec.speaker_id:
                keys.append(("speaker", f"{rec.dataset}:{rec.speaker_id}"))
            if rec.sha256:
                keys.append(("sha256", rec.sha256))
            for k in keys:
                if k in key_to_first:
                    uf.union(idx, key_to_first[k])
                else:
                    key_to_first[k] = idx
        buckets: dict[int, list[int]] = defaultdict(list)
        for idx in range(len(records)):
            buckets[uf.find(idx)].append(idx)
        return list(buckets.values())

    def split(
        self,
        records: list[ManifestRecord],
        holdout_generators: set[str] | None = None,
        group_by_source: bool = True,
        group_by_identity: bool = True,
    ) -> list[ManifestRecord]:
        holdout_gens = {g.lower() for g in (holdout_generators or set())}
        result = [r.model_copy(deep=True) for r in records]

        eligible_indices: list[int] = []
        for idx, rec in enumerate(result):
            if rec.dataset.lower() in self.strict_holdout_datasets or rec.official_split == "final_holdout_only":
                rec.project_split = "final_holdout"
                continue
            if rec.generator_id and rec.generator_id.lower() in holdout_gens:
                rec.project_split = "unseen_generator_test"
                continue
            eligible_indices.append(idx)

        if not eligible_indices:
            return result

        eligible_records = [result[i] for i in eligible_indices]
        groups = self._build_groups(eligible_records, group_by_source, group_by_identity)
        rng = random.Random(self.seed)
        rng.shuffle(groups)

        n_total = len(eligible_indices)
        target_train = max(1, int(round(n_total * self.train_ratio))) if n_total >= 3 else n_total
        target_val = int(round(n_total * self.val_ratio))
        train_groups: list[list[int]] = []
        val_groups: list[list[int]] = []
        test_groups: list[list[int]] = []
        n_train = 0
        n_val = 0

        for grp in groups:
            if n_train < target_train or (not train_groups and n_total >= 1):
                train_groups.append(grp)
                n_train += len(grp)
            elif n_val < target_val or (not val_groups and n_total >= 3):
                val_groups.append(grp)
                n_val += len(grp)
            else:
                test_groups.append(grp)

        for grp in train_groups:
            for local_i in grp:
                result[eligible_indices[local_i]].project_split = "train"
        for pos, grp in enumerate(val_groups):
            split_name = (
                "calibration"
                if (len(val_groups) >= 2 and pos >= int(round(len(val_groups) * (1.0 - self.calibration_fraction_of_val))))
                else "val"
            )
            for local_i in grp:
                result[eligible_indices[local_i]].project_split = split_name
        for grp in test_groups:
            for local_i in grp:
                result[eligible_indices[local_i]].project_split = "test"

        return result

    def assign_oof_folds(
        self,
        records: list[ManifestRecord],
        num_folds: int = 5,
        group_by_source: bool = True,
        group_by_identity: bool = True,
    ) -> list[ManifestRecord]:
        if num_folds < 2:
            raise ValueError("num_folds must be >= 2.")
        out = [r.model_copy(deep=True) for r in records]
        train_idx = [
            i for i, r in enumerate(out)
            if r.project_split == "train"
            and r.dataset.lower() not in self.strict_holdout_datasets
        ]
        if not train_idx:
            raise DataLeakageError("No eligible 'train' records available for OOF fold assignment.")
        groups = self._build_groups([out[i] for i in train_idx], group_by_source, group_by_identity)
        rng = random.Random(self.seed)
        rng.shuffle(groups)
        for g_pos, grp in enumerate(groups):
            fold = g_pos % num_folds
            for local_i in grp:
                out[train_idx[local_i]].oof_fold = fold
        return out

    def assert_not_holdout_for_development(
        self, records: list[ManifestRecord], purpose: str = "training"
    ) -> None:
        violations = [
            r.sample_id
            for r in records
            if r.dataset.lower() in self.strict_holdout_datasets
            or r.official_split == "final_holdout_only"
            or r.project_split == "final_holdout"
        ]
        if violations:
            raise DataLeakageError(
                f"Strict holdout dataset (e.g. DF26) is prohibited for {purpose}! "
                f"Found {len(violations)} violating records, first={violations[0]}"
            )

    def verify_no_leakage(self, records: list[ManifestRecord], raise_on_error: bool = True) -> dict[str, Any]:
        """Audit split assignments for source, identity, speaker, SHA-256, and DF26 violations."""
        errors: list[str] = []
        dev_splits = {"train", "val", "calibration"}
        key_splits: dict[str, set[str]] = defaultdict(set)

        for r in records:
            sp = r.project_split or "unassigned"
            if sp in dev_splits and (
                r.dataset.lower() in self.strict_holdout_datasets
                or r.official_split == "final_holdout_only"
            ):
                errors.append(f"DF26/holdout record {r.sample_id} assigned to development split '{sp}'")
            if sp == "unassigned":
                continue
            if r.source_video_id:
                key_splits[f"source:{r.dataset}:{r.source_video_id}"].add(sp)
            if r.identity_id:
                key_splits[f"identity:{r.dataset}:{r.identity_id}"].add(sp)
            if r.speaker_id:
                key_splits[f"speaker:{r.dataset}:{r.speaker_id}"].add(sp)
            if r.sha256:
                key_splits[f"sha256:{r.sha256}"].add(sp)

        overlaps = {k: sorted(v) for k, v in key_splits.items() if len(v) > 1}
        if overlaps:
            sample_items = list(overlaps.items())[:5]
            errors.append(f"Cross-split entity overlap detected ({len(overlaps)} keys): {sample_items}")

        report = {"passed": len(errors) == 0, "error_count": len(errors), "errors": errors, "overlaps": overlaps}
        if errors and raise_on_error:
            raise DataLeakageError("; ".join(errors))
        return report
