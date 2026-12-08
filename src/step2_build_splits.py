"""Step 2: build manifests, assign speaker-independent folds, validate zero leakage, report."""

from __future__ import annotations

import json

import pandas as pd

from config import PROJECT_ROOT, load_config, resolve_path
from data_manifest import build_cremad_manifest, build_ravdess_manifest
from splits import assign_folds, manifest_path, validate_no_leakage


def main() -> None:
    cfg = load_config()
    n_splits, seed = cfg["n_splits"], cfg["random_seed"]
    classes = cfg["common_emotions"]
    tables_dir = PROJECT_ROOT / "reports" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    resolve_path(cfg["paths"]["processed_dir"]).mkdir(parents=True, exist_ok=True)

    builders = {"crema_d": build_cremad_manifest, "ravdess": build_ravdess_manifest}
    expected = {"crema_d": (7442, 91), "ravdess": (1056, 24)}
    summary = {}

    for name, builder in builders.items():
        df = builder(cfg)
        n_clips, n_spk = expected[name]
        assert len(df) == n_clips, f"{name}: expected {n_clips} clips, got {len(df)}"
        assert df.speaker_id.nunique() == n_spk, f"{name}: expected {n_spk} speakers"

        df = assign_folds(df, n_splits, seed)
        report = validate_no_leakage(df, n_splits)

        # Determinism check: rebuilding folds must give the identical assignment
        df_again = assign_folds(builder(cfg), n_splits, seed)
        assert (df_again["fold"].values == df["fold"].values).all(), "Fold assignment not deterministic!"

        df.to_csv(manifest_path(name), index=False)
        # Small, media-free fold assignment committed to Git for exact reproducibility
        splits_dir = PROJECT_ROOT / "configs" / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        df[["clip_id", "speaker_id", "label", "fold"]].to_csv(splits_dir / f"{name}_folds.csv", index=False)

        fold_table = pd.DataFrame(report["per_fold"])
        dist = pd.crosstab(df["fold"], df["label"]).reindex(columns=classes)
        dist_pct = (dist.div(dist.sum(axis=1), axis=0) * 100).round(1)
        fold_table.to_csv(tables_dir / f"step2_{name}_folds.csv", index=False)
        dist.to_csv(tables_dir / f"step2_{name}_fold_class_counts.csv")

        summary[name] = {
            "n_clips": report["n_clips"],
            "n_speakers": report["n_speakers"],
            "per_fold": report["per_fold"],
            "class_pct_per_fold": dist_pct.to_dict(orient="index"),
            "leakage_checks_passed": True,
            "deterministic": True,
        }

        print(f"\n=== {name.upper()}  ({report['n_clips']} clips, {report['n_speakers']} speakers) ===")
        print(fold_table.drop(columns="test_speakers").to_string(index=False))
        print("\nClass distribution per test fold (%):")
        print(dist_pct.to_string())

    with open(PROJECT_ROOT / "reports" / "step2_splits_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nAll zero-leakage and determinism assertions PASSED.")


if __name__ == "__main__":
    main()
