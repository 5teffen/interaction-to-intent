"""
Stage 1: XGBoost on Summary Features
=====================================
Sequence-level classification using fixed-length summary feature vectors.

The boosting budget is chosen by nested leave-one-dataset-out on the three
development datasets. `--n-estimators` is the common maximum every curve is
run to. Trees are fit without an eval set, then each prefix is scored with
validation macro-F1. A prefix of k trees matches a fresh model of k trees, so
the outer score reads that checkpoint and the recipes model is a fresh fit of
the epoch chosen from the three two-dataset curves.

Modes:
    cv    — nested selection only; writes outer scores and the final budget
    full  — fresh fit on all development datasets, then one test evaluation
    both  — cv, then the fresh fit for the budget those development curves chose

Usage:
    python train_stage1_xgboost.py --data train_summary.pkl --save-model checkpoints/

    python train_stage1_xgboost.py --data train_summary.pkl --mode full \
        --test-data test_summary.pkl --cv-checkpoint checkpoints/xgboost_loso_cv.pkl \
        --save-model checkpoints/

    python train_stage1_xgboost.py --data train_summary.pkl --mode both \
        --test-data test_summary.pkl --save-model checkpoints/
"""

import argparse
import pickle
import sys
import numpy as np
from collections import Counter
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier

import src.constants as C
from src.constants import N_CLASSES, TASK_SHORT, TASK_LABEL_MAP, TRAIN_DATASETS
from src.constants import (
    get_label_scheme, select_feature_indices, resolve_group_features,
    SUMMARY_FEATURE_GROUPS,
)
from src.training import (
    print_loso_summary, save_cv_checkpoint, resolve_n_epochs,
    standardize_per_source, write_cv_json, save_test_results, run_nested_lodo,
    macro_f1, classification_metrics,
)
from src.metrics import metric_bundle, format_bundle


def load_data(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def _make_xgb(args, patience=None, n_estimators_override=None):
    """Create an XGBClassifier from argparse hyperparameters."""
    kwargs = dict(
        n_estimators=n_estimators_override or args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        min_child_weight=args.min_child_weight,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        objective="multi:softprob",
        num_class=N_CLASSES,
        eval_metric="mlogloss",
        random_state=args.seed,
        tree_method="hist",
        n_jobs=1,
        verbosity=0,
    )
    if patience is not None:
        kwargs["early_stopping_rounds"] = patience
    return XGBClassifier(**kwargs)


# ── Nested leave-one-dataset-out ─────────────────────────────────────────────

def _split_xy(features, labels, datasets, sources):
    idx = np.where(np.isin(datasets, list(sources)))[0]
    return features[idx], labels[idx], datasets[idx]


def run_nested_cv(features, labels, datasets, feature_names, task_map, args):
    """
    Six one-dataset boosters choose the outer checkpoints. Three two-dataset
    boosters are fit to the common maximum with no eval set; the outer score
    reads one prefix, and the full prefix curves choose the final budget.
    """
    print(f"\n  Model: XGBoost  |  common maximum: {args.n_estimators} rounds")
    print("  No eval set during fitting. Validation macro-F1 is scored "
          "on each prefix afterwards.")

    def fit_run(train_sources, val_source, capture_epoch):
        X_train, y_train, src_train = _split_xy(
            features, labels, datasets, train_sources,
        )
        X_val, y_val, src_val = _split_xy(
            features, labels, datasets, [val_source],
        )
        if len(y_train) == 0 or len(y_val) == 0:
            raise ValueError(
                f"empty split train={list(train_sources)} val={val_source}"
            )
        print(f"      n_train={len(y_train)}  n_val={len(y_val)}  "
              f"val labels={dict(Counter(y_val))}")

        if args.normalize == "per-source":
            X_train = standardize_per_source(X_train, src_train)
            X_val = standardize_per_source(X_val, src_val)
        else:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)

        n_rounds = args.n_estimators
        if capture_epoch is not None and not (1 <= capture_epoch <= n_rounds):
            raise ValueError(
                f"capture_epoch {capture_epoch} is outside 1..{n_rounds}"
            )
        # Held-out labels are not passed to fit. Early stopping would let
        # them choose the number of trees.
        model = _make_xgb(args, patience=None, n_estimators_override=n_rounds)
        model.fit(X_train, y_train, verbose=False)

        curve = []
        captured_pred = None
        for k in range(1, n_rounds + 1):
            pred = model.predict(X_val, iteration_range=(0, k))
            curve.append(macro_f1(y_val, pred, N_CLASSES))
            if capture_epoch is not None and k == capture_epoch:
                captured_pred = pred
            if k % 100 == 0 or k == n_rounds or k == capture_epoch:
                print(f"      round {k:4d}/{n_rounds}: "
                      f"val_macro_f1={curve[-1]:.4f}", flush=True)

        out = {"curve": curve, "n_train": len(y_train), "n_val": len(y_val)}
        if capture_epoch is not None:
            if captured_pred is None:
                raise RuntimeError(f"round {capture_epoch} was not captured")
            out["y_true"] = y_val
            out["y_pred"] = captured_pred
            out["metrics"] = classification_metrics(y_val, captured_pred, N_CLASSES)
        return out

    result = run_nested_lodo(list(TRAIN_DATASETS), fit_run)
    fold_results = result["fold_results"]
    selection = result["selection"]

    print_loso_summary(fold_results,
                       ["accuracy", "f1_macro", "f1_weighted", "mcc", "kappa"])
    print(f"\n  Fresh-fit rounds (mean of the two-dataset curves): "
          f"{selection['final_epoch']}")

    bundle = metric_bundle(
        result["y_true"], result["y_pred"], n_classes=N_CLASSES, n_boot=2000,
    )
    print(f"\n  Chance-corrected agreement (outer checkpoints, 95% bootstrap CI):")
    print(f"    {format_bundle(bundle, keys=['mcc', 'kappa', 'balanced_accuracy'])}")

    target_names = [TASK_LABEL_MAP[i] for i in range(N_CLASSES)]
    print(f"\n  Classification Report (outer checkpoints aggregated):")
    print(classification_report(
        result["y_true"], result["y_pred"], target_names=target_names, digits=4,
    ))

    cm = confusion_matrix(result["y_true"], result["y_pred"])
    print("  Confusion Matrix:")
    print(f"  {'':>10s}  " + "  ".join(f"{s:>7s}" for s in TASK_SHORT))
    for i, row in enumerate(cm):
        print(f"  {TASK_SHORT[i]:>10s}  " + "  ".join(f"{v:7d}" for v in row))

    if args.save_model:
        save_dir = Path(args.save_model)
        save_dir.mkdir(parents=True, exist_ok=True)
        date_str = datetime.now().strftime("%Y%m%d")
        cv_path = save_dir / f"xgboost_{args.label_scheme}_loso_cv_{date_str}.pkl"
        save_cv_checkpoint(cv_path, fold_results, model_config={
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "learning_rate": args.learning_rate,
        }, extra={
            "feature_names": feature_names,
            "task_label_map": task_map,
        }, selection=selection)

    return fold_results, selection


# ── Full Training + Test Evaluation ──────────────────────────────────────────

def run_full_training(features, labels, train_sources, n_estimators, test_data,
                      feature_names, task_map, args):
    print(f"\n{'='*70}")
    print(f"  Full Training | XGBoost | n_estimators={n_estimators}")
    print(f"{'='*70}")

    # Fresh fit on every development dataset for the budget chosen from the
    # two-dataset curves. The test set is not an eval set: it is scored once
    # after fitting.
    scaler = None
    if args.normalize == "per-source":
        X_train = standardize_per_source(features, train_sources)
    else:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(features)

    X_test, y_test = None, None
    if test_data is not None:
        if args.normalize == "per-source":
            test_sources = np.array([m["dataset"] for m in test_data["metadata"]])
            X_test = standardize_per_source(test_data["features"], test_sources)
        else:
            X_test = scaler.transform(test_data["features"])
        y_test = test_data["labels"]
        print(f"  Train: {len(features)} seqs | Test: {len(y_test)} seqs")

    model = _make_xgb(args, patience=None, n_estimators_override=n_estimators)
    model.fit(X_train, labels, verbose=False)

    if test_data is not None:
        y_pred = model.predict(X_test)
        scored = classification_metrics(y_test, y_pred, N_CLASSES)
        acc = scored["accuracy"]
        f1_m = scored["f1_macro"]
        f1_w = scored["f1_weighted"]

        bundle = metric_bundle(y_test, y_pred, n_classes=N_CLASSES, n_boot=2000)
        print(f"\n  Test Results:")
        print(f"    Accuracy:     {acc:.4f}")
        print(f"    F1 (macro):   {f1_m:.4f}")
        print(f"    F1 (weight):  {f1_w:.4f}")
        print(f"    Agreement (95% bootstrap CI): "
              f"{format_bundle(bundle, keys=['mcc', 'kappa', 'balanced_accuracy'])}")

        target_names = [TASK_LABEL_MAP[i] for i in range(N_CLASSES)]
        print(classification_report(y_test, y_pred, target_names=target_names, digits=4))

        cm = confusion_matrix(y_test, y_pred, labels=list(range(N_CLASSES)))
        print("  Confusion Matrix:")
        print(f"  {'':>10s}  " + "  ".join(f"{s:>7s}" for s in TASK_SHORT))
        for i, row in enumerate(cm):
            print(f"  {TASK_SHORT[i]:>10s}  " + "  ".join(f"{v:7d}" for v in row))

        if args.save_model:
            save_test_results(args.save_model, f"xgboost_{args.label_scheme}", {
                "model": "xgboost", "label_scheme": args.label_scheme,
                "normalize": args.normalize,
                "accuracy": float(acc), "f1_macro": float(f1_m), "f1_weighted": float(f1_w),
                "mcc": bundle["mcc"]["value"], "kappa": bundle["kappa"]["value"],
                "confusion_matrix": cm.tolist(),
                "labels": [task_map[i] for i in range(N_CLASSES)],
            })

    # Save model
    if args.save_model:
        save_dir = Path(args.save_model)
        save_dir.mkdir(parents=True, exist_ok=True)
        date_str = datetime.now().strftime("%Y%m%d")
        save_path = save_dir / f"stage1_xgboost_{args.label_scheme}_{date_str}.pkl"

        save_obj = {
            "model": model,
            "scaler": scaler,
            "feature_names": feature_names,
            "task_label_map": task_map,
            "model_config": {
                "n_estimators": n_estimators,
                "max_depth": args.max_depth,
                "learning_rate": args.learning_rate,
            },
            "normalize": args.normalize,
            "label_scheme": args.label_scheme,
            "mode": "full",
        }
        with open(save_path, "wb") as f:
            pickle.dump(save_obj, f)
        print(f"  Saved model to {save_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stage 1: XGBoost Training")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to train_summary.pkl")
    parser.add_argument("--test-data", type=str, default=None,
                        help="Path to test_summary.pkl (required for full mode)")
    parser.add_argument("--mode", choices=["cv", "full", "both"], default="cv",
                        help="cv=nested epoch selection, full=fresh fit+one test "
                             "eval, both=selection then the fresh fit")
    parser.add_argument("--save-model", type=str, default=None,
                        help="Directory to save checkpoints")
    parser.add_argument("--cv-checkpoint", type=str, default=None,
                        help="Path to prior LOSO CV checkpoint (for full mode)")
    parser.add_argument("--fixed-iterations", type=int, default=None,
                        help="Override n_estimators for full mode")
    parser.add_argument("--n-estimators", type=int, default=300,
                        help="Common maximum boosting rounds. Every inner and "
                             "development run trains for this many rounds.")
    parser.add_argument("--patience", type=int, default=15,
                        help="Unused. Rounds are not chosen by early stopping.")
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--min-child-weight", type=int, default=3)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-scheme", choices=["fine", "coarse"], default="fine",
                        help="fine=7 tasks, coarse=3 interaction groups")
    parser.add_argument("--normalize", choices=["global", "per-source"], default="global",
                        help="global=one scaler on pooled train; per-source=each "
                             "source standardized by its own stats (Option A)")
    parser.add_argument("--drop-group", type=str, default=None,
                        help="Ablation: drop one summary feature group (see "
                             "SUMMARY_FEATURE_GROUPS in constants)")
    parser.add_argument("--keep-only", type=str, default=None,
                        help="Ablation: keep only one summary feature group")
    parser.add_argument("--cv-json", type=str, default=None,
                        help="Write machine-readable LOSO CV summary to this path")
    args = parser.parse_args()

    if args.mode in ("full", "both") and args.test_data is None:
        parser.error("--test-data is required for full/both mode")
    if args.mode == "full" and args.cv_checkpoint is None and args.fixed_iterations is None:
        parser.error("--cv-checkpoint or --fixed-iterations required for full mode")

    np.random.seed(args.seed)

    # Activate the label scheme: rebind module globals so all helpers below
    # (which read N_CLASSES / TASK_LABEL_MAP / TASK_SHORT) use the active scheme.
    global N_CLASSES, TASK_LABEL_MAP, TASK_SHORT
    scheme = get_label_scheme(args.label_scheme)
    N_CLASSES = C.N_CLASSES = scheme["n_classes"]
    TASK_LABEL_MAP = C.TASK_LABEL_MAP = scheme["label_map"]
    TASK_SHORT = C.TASK_SHORT = scheme["short"]
    print(f"Label scheme: {args.label_scheme} ({N_CLASSES} classes)")

    print("Loading training data...")
    data = load_data(args.data)
    features = data["features"]
    labels = scheme["remap"](data["labels"])
    metadata = data["metadata"]
    feature_names = data["feature_names"]
    task_map = scheme["label_map"]

    datasets = np.array([m["dataset"] for m in metadata])

    # Feature-group ablation: mask columns before any training. Groups are
    # resolved against the canonical SUMMARY_FEATURE_NAMES order (the pkl may
    # store generic column labels), with a dimension guard for safety.
    keep_idx = None
    if args.drop_group or args.keep_only:
        canon = C.SUMMARY_FEATURE_NAMES
        if features.shape[1] != len(canon):
            raise ValueError(
                f"summary feature dim {features.shape[1]} != {len(canon)} canonical; "
                "cannot map feature groups"
            )
        grp = args.drop_group or args.keep_only
        sel = resolve_group_features(SUMMARY_FEATURE_GROUPS, grp)
        if args.drop_group:
            keep_idx = select_feature_indices(canon, drop=sel)
            print(f"  Ablation: dropping group '{grp}' ({len(sel)} features)")
        else:
            keep_idx = select_feature_indices(canon, keep=sel)
            print(f"  Ablation: keeping only group '{grp}' ({len(sel)} features)")
        features = features[:, keep_idx]
        feature_names = [canon[i] for i in keep_idx]

    print(f"  {len(features)} sequences, {features.shape[1]} features")
    print(f"  Sources: {dict(Counter(datasets))}")

    fold_results = None
    selection = None

    if args.mode in ("cv", "both"):
        fold_results, selection = run_nested_cv(
            features, labels, datasets, feature_names, task_map, args,
        )
        if args.cv_json:
            write_cv_json(
                args.cv_json, fold_results, model="xgboost",
                label_scheme=args.label_scheme, normalize=args.normalize,
                seed=args.seed,
                ablation={"drop_group": args.drop_group, "keep_only": args.keep_only},
                selection=selection,
            )

    if args.mode in ("full", "both"):
        n_estimators = resolve_n_epochs(args, fold_results, selection=selection)
        print(f"\n  Using n_estimators={n_estimators} for the fresh fit on all "
              f"development datasets")

        test_data = load_data(args.test_data) if args.test_data else None
        if test_data is not None:
            test_data["labels"] = scheme["remap"](test_data["labels"])
            if keep_idx is not None:
                test_data["features"] = test_data["features"][:, keep_idx]
        run_full_training(
            features, labels, datasets, n_estimators, test_data, feature_names,
            task_map, args,
        )


if __name__ == "__main__":
    main()
