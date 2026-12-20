"""Read the overnight results and print the numbers that matter.

Usage:  python read_results.py WORKTREE [--json OUT.json]

Finds the newest results/haneen_arastance_full_data_* run, reads the artifacts
the notebook writes, and prints one readable block. Missing files are reported
as MISSING rather than guessed at, so a partial night still reads honestly.
"""

import argparse
import json
import os
import sys

RUN_PREFIX = "haneen_arastance_full_data_"


def load_json(path):
    try:
        with open(path, encoding="utf-8-sig") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None
    except Exception as error:  # a half-written file must not crash the summary
        return {"_unreadable": "%s: %s" % (type(error).__name__, error)}


def newest_run(results_dir):
    if not os.path.isdir(results_dir):
        return None
    runs = [name for name in os.listdir(results_dir)
            if name.startswith(RUN_PREFIX) and os.path.isdir(os.path.join(results_dir, name))]
    if not runs:
        return None
    return os.path.join(results_dir, sorted(runs)[-1])


def pick(mapping, *keys, default=None):
    current = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("worktree")
    parser.add_argument("--json", dest="json_out")
    args = parser.parse_args(argv)

    root = os.path.abspath(args.worktree)
    summary = {"worktree": root}

    run = newest_run(os.path.join(root, "results"))
    summary["run_directory"] = os.path.relpath(run, root) if run else None

    manifest = load_json(os.path.join(run, "run_manifest.json")) if run else None
    experiment = load_json(os.path.join(run, "standard_cross_entropy", "experiment.json")) if run else None
    development = load_json(os.path.join(run, "standard_cross_entropy", "development_report.json")) if run else None
    selection = load_json(os.path.join(run, "selection_frozen.json")) if run else None
    comparison = load_json(os.path.join(run, "baseline_vs_finetuned", "comparison.json")) if run else None
    augmentation = pick(manifest, "train_augmentation")
    calibration = load_json(os.path.join(run, "thresholds_frozen.json")) if run else None
    bootstrap = load_json(os.path.join(run, "development_bootstrap.json")) if run else None
    embedding = load_json(os.path.join(run, "embedding_arm_development.json")) if run else None
    arms = load_json(os.path.join(run, "arm_comparison.json")) if run else None
    test_report = load_json(os.path.join(run, "final_test_report.json")) if run else None
    evaluation = load_json(os.path.join(root, "overnight_output", "eval_arafacts_repo_split.json"))
    evaluation_seeded = load_json(os.path.join(root, "overnight_output", "eval_arafacts_seeded.json"))

    premise = pick(manifest, "tokenization_and_memory_audit", "premise_input") or {}
    before = pick(manifest, "tokenization_and_memory_audit", "truncation_rates_percent") or {}
    after = premise.get("truncation_rates_percent") or {}

    summary["truncation"] = {
        "before_whole_article_512": before.get("512"),
        "before_whole_article_256": before.get("256"),
        "after_best_chunk_512": after.get("512"),
        "mode": premise.get("mode"),
        "window": premise.get("window"),
        "max_length": premise.get("max_length"),
        "fallback_rows": premise.get("fallback_rows"),
    }
    summary["data"] = {
        "train_rows": manifest.get("train_count") if isinstance(manifest, dict) else None,
        "validation_rows": manifest.get("validation_count") if isinstance(manifest, dict) else None,
        "train_label_counts": manifest.get("train_label_counts") if isinstance(manifest, dict) else None,
    }
    summary["training"] = {
        "best_epoch": experiment.get("best_epoch") if isinstance(experiment, dict) else None,
        "completed_epochs": experiment.get("completed_epochs") if isinstance(experiment, dict) else None,
        "best_validation_macro_f1_pct": experiment.get("best_validation_macro_f1_pct")
        if isinstance(experiment, dict) else None,
        "class_weights": experiment.get("class_weights") if isinstance(experiment, dict) else None,
        "scheduler": experiment.get("scheduler") if isinstance(experiment, dict) else None,
        "gradient_clip_norm": experiment.get("gradient_clip_norm") if isinstance(experiment, dict) else None,
        "trainable_parameters": experiment.get("trainable_parameters") if isinstance(experiment, dict) else None,
        "seconds": experiment.get("training_seconds") if isinstance(experiment, dict) else None,
    }
    summary["development"] = {
        "accuracy": pick(development, "metrics", "accuracy"),
        "macro_f1": pick(development, "metrics", "macro_f1"),
        "per_class_recall": {
            label: pick(development, "per_class", label, "recall")
            for label in ("Agree", "Disagree", "Discuss", "Unrelated")
        } if isinstance(development, dict) else None,
        "highest_accuracy_pct": selection.get("highest_development_accuracy_pct")
        if isinstance(selection, dict) else None,
        "selected_epoch": selection.get("selected_epoch") if isinstance(selection, dict) else None,
    }
    summary["augmentation"] = {
        "enabled": pick(augmentation, "enabled"),
        "labels_before": pick(augmentation, "labels_before"),
        "labels_after": pick(augmentation, "labels_after"),
        "added_rows": pick(augmentation, "added_rows"),
        "rows_after": pick(augmentation, "rows_after"),
    } if isinstance(augmentation, dict) else None
    summary["calibration"] = {
        "thresholds": pick(calibration, "thresholds"),
        "argmax_macro_f1": pick(calibration, "argmax_metrics", "macro_f1"),
        "calibrated_macro_f1": pick(calibration, "calibrated_metrics", "macro_f1"),
        "argmax_recall": pick(calibration, "argmax_metrics", "per_class_recall"),
        "calibrated_recall": pick(calibration, "calibrated_metrics", "per_class_recall"),
        "macro_f1_ci95_argmax": pick(bootstrap, "macro_f1", "argmax"),
        "macro_f1_ci95_calibrated": pick(bootstrap, "macro_f1", "calibrated"),
        "resamples": pick(bootstrap, "resamples"),
    }
    summary["embedding_arm"] = {
        "encoder": pick(embedding, "encoder"),
        "argmax_macro_f1": pick(embedding, "argmax_metrics", "macro_f1"),
        "calibrated_macro_f1": pick(embedding, "calibrated_metrics", "macro_f1"),
        "calibrated_recall": pick(embedding, "calibrated_metrics", "per_class_recall"),
        "macro_f1_ci95_calibrated": pick(embedding, "bootstrap_ci", "macro_f1", "calibrated"),
    } if isinstance(embedding, dict) else None
    summary["arm_comparison"] = arms if isinstance(arms, dict) else None
    summary["test"] = {
        "status": pick(test_report, "status"),
        "sample_count": pick(test_report, "sample_count"),
        "macro_f1_argmax": pick(test_report, "metrics", "macro_f1"),
        "accuracy_argmax": pick(test_report, "metrics", "accuracy"),
        "per_class_recall_argmax": {
            label: pick(test_report, "per_class", label, "recall")
            for label in ("Agree", "Disagree", "Discuss", "Unrelated")
        } if isinstance(test_report, dict) else None,
        "macro_f1_calibrated": pick(test_report, "calibrated_metrics", "macro_f1"),
        "per_class_recall_calibrated": pick(test_report, "calibrated_metrics", "per_class_recall"),
        "macro_f1_ci95_calibrated": pick(test_report, "bootstrap_ci", "macro_f1", "calibrated"),
        "augmented_rows_overlapping_test": pick(test_report, "augmented_train_rows_overlapping_test"),
        "thresholds": pick(test_report, "thresholds_used"),
    } if isinstance(test_report, dict) else None
    summary["comparison"] = pick(comparison, "comparison_table")
    summary["arafacts"] = {
        "repo_split": pick(evaluation, "metrics"),
        "seeded_split": pick(evaluation_seeded, "metrics"),
    }

    print("")
    print("=" * 78)
    print("OVERNIGHT RESULTS")
    print("=" * 78)
    print("run directory      : %s" % (summary["run_directory"] or "MISSING (no results run found)"))
    print("")
    print("truncation, 512 tokens")
    print("  before (whole article) : %s%%" % summary["truncation"]["before_whole_article_512"])
    print("  after  (%s)      : %s%%" % (summary["truncation"]["mode"] or "?",
                                        summary["truncation"]["after_best_chunk_512"]))
    print("  premise window         : %s tokens, max_length %s, fallbacks %s"
          % (summary["truncation"]["window"], summary["truncation"]["max_length"],
             summary["truncation"]["fallback_rows"]))
    print("")
    print("training")
    print("  rows                   : train %s / development %s"
          % (summary["data"]["train_rows"], summary["data"]["validation_rows"]))
    print("  best epoch             : %s of %s" % (summary["training"]["best_epoch"],
                                                   summary["training"]["completed_epochs"]))
    print("  best development macroF1: %s" % summary["training"]["best_validation_macro_f1_pct"])
    print("  weights / scheduler / clip: %s / %s / %s"
          % (bool(summary["training"]["class_weights"]), summary["training"]["scheduler"],
             summary["training"]["gradient_clip_norm"]))
    print("")
    print("development metrics")
    print("  accuracy               : %s" % summary["development"]["accuracy"])
    print("  macro F1               : %s" % summary["development"]["macro_f1"])
    print("  per-class recall       : %s" % summary["development"]["per_class_recall"])
    print("  highest accuracy, pct  : %s (epoch %s)"
          % (summary["development"]["highest_accuracy_pct"], summary["development"]["selected_epoch"]))
    print("")
    augmentation = summary["augmentation"] or {}
    print("train augmentation")
    print("  enabled                : %s" % augmentation.get("enabled"))
    print("  labels before          : %s" % augmentation.get("labels_before"))
    print("  labels after           : %s" % augmentation.get("labels_after"))
    print("  added / rows used      : %s / %s"
          % (augmentation.get("added_rows"), augmentation.get("rows_after")))
    print("")
    calibration = summary["calibration"]
    print("development, plain argmax vs calibrated thresholds")
    print("  macro F1               : %s -> %s"
          % (calibration["argmax_macro_f1"], calibration["calibrated_macro_f1"]))
    print("  95%% CI (calibrated)    : %s (%s resamples)"
          % (calibration["macro_f1_ci95_calibrated"], calibration["resamples"]))
    print("  thresholds             : %s" % calibration["thresholds"])
    print("  recall argmax          : %s" % calibration["argmax_recall"])
    print("  recall calibrated      : %s" % calibration["calibrated_recall"])
    print("")
    embedding_arm = summary["embedding_arm"]
    if embedding_arm:
        print("second arm: %s + logistic regression (same Train rows, same Development rows)"
              % embedding_arm["encoder"])
        print("  macro F1 argmax        : %s" % embedding_arm["argmax_macro_f1"])
        print("  macro F1 calibrated    : %s" % embedding_arm["calibrated_macro_f1"])
        print("  95%% CI (calibrated)    : %s" % embedding_arm["macro_f1_ci95_calibrated"])
        print("  recall calibrated      : %s" % embedding_arm["calibrated_recall"])
    else:
        print("second arm: MISSING (the embedding arm did not run)")
    print("")
    test = summary["test"]
    if test and test.get("status") == "completed":
        print("final Test evaluation (read once, after all tuning)")
        print("  rows                   : %s" % test["sample_count"])
        print("  macro F1 argmax        : %s" % test["macro_f1_argmax"])
        print("  macro F1 calibrated    : %s" % test["macro_f1_calibrated"])
        print("  95%% CI (calibrated)    : %s" % test["macro_f1_ci95_calibrated"])
        print("  recall argmax          : %s" % test["per_class_recall_argmax"])
        print("  recall calibrated      : %s" % test["per_class_recall_calibrated"])
        print("  augmented rows that collide with a Test row: %s"
              % test["augmented_rows_overlapping_test"])
    else:
        print("final Test evaluation  : MISSING (did not run)")
    print("")
    if summary["comparison"]:
        print("baseline vs fine-tuned")
        for row in summary["comparison"]:
            print("  %-22s %10s -> %10s  (%+.2f)"
                  % (row.get("Measurement"), round(row.get("Pre-Fine-Tuning", 0), 3),
                     round(row.get("Post-Fine-Tuning", 0), 3), row.get("Delta", 0)))
        print("")
    print("AraFacts verdict layer")
    for name in ("repo_split", "seeded_split"):
        metrics = summary["arafacts"][name]
        if not metrics:
            print("  %-13s: MISSING (evaluation did not run)" % name)
            continue
        print("  %-13s: coverage %s | accuracy among answered %s | macro F1 %s | three-way %s"
              % (name, metrics.get("coverage"), metrics.get("accuracy_among_answered"),
                 metrics.get("macro_f1_answered"), metrics.get("macro_f1_three_way")))
    print("=" * 78)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        print("summary written to %s" % args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
