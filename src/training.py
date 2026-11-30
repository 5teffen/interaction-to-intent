"""Shared training utilities for cross-dataset epoch selection."""

import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.metrics import agreement_scores


def loso_splits(
    datasets: np.ndarray,
    train_sources: list[str],
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """
    Generate Leave-One-Source-Out splits.

    Each fold holds out one source for validation and trains on the rest.
    LOSO grouping is automatically correct: entire datasets are on one side
    of each split, so all users/sessions from a source stay together.

    Returns list of (train_idx, val_idx, held_out_source) tuples.
    """
    folds = []
    for held_out in train_sources:
        val_mask = datasets == held_out
        train_mask = np.isin(datasets, [s for s in train_sources if s != held_out])
        folds.append((np.where(train_mask)[0], np.where(val_mask)[0], held_out))
    return folds


def nested_lodo_schedule(sources: list[str]) -> list[dict]:
    """
    Plan nested leave-one-dataset-out epoch selection.

    Each outer dataset is held out of the decision about how long to train.
    The other two datasets simulate that decision in both directions: train
    on one and record validation macro-F1 on the other, then swap. The outer
    model is then trained on those same two datasets. With the development
    sources in their given order, the returned folds follow that order.

    Both inner directions are kept. Their order does not matter because the
    curves are averaged with equal weight.
    """
    sources = list(sources)
    if len(set(sources)) != len(sources):
        raise ValueError(f"development dataset names must be unique, got {sources}")
    if len(sources) != 3:
        raise ValueError(
            "nested leave-one-dataset-out is defined for exactly 3 "
            f"development datasets, got {sources}"
        )
    plan = []
    for outer in sources:
        pair = [s for s in sources if s != outer]
        train_a, train_b = pair
        plan.append({
            "outer": outer,
            "inner_runs": [(train_a, train_b), (train_b, train_a)],
            "refit_sources": [train_a, train_b],
        })
    return plan


def _curve_list(curve) -> list[float]:
    """Validate one per-epoch score vector and return plain floats."""
    arr = np.asarray(curve, dtype=float)
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise ValueError(
            "a validation curve must be a non-empty 1-D sequence, "
            f"got shape {getattr(arr, 'shape', None)}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("validation curve contains a non-finite score")
    return [float(x) for x in arr]


def select_epoch(curves: list) -> tuple[int, np.ndarray]:
    """
    Choose an epoch by averaging validation scores at each epoch.

    Every curve has equal weight, regardless of how many examples produced
    it. The chosen epoch is the highest mean. An exact tie goes to the
    earlier epoch. Averaging the scores, rather than the per-curve peak
    epochs, is what shows whether a compromise epoch is actually good.

    Curves must already have been run to the same maximum epoch.
    Returns (epoch_1based, mean_curve).
    """
    if not curves:
        raise ValueError("select_epoch requires at least one curve")
    rows = [_curve_list(c) for c in curves]
    width = len(rows[0])
    lengths = [len(r) for r in rows]
    if any(n != width for n in lengths):
        raise ValueError(
            "validation curves must share a common maximum epoch, "
            f"got lengths {lengths}"
        )
    mean = np.asarray(rows, dtype=float).mean(axis=0)
    # First maximum: an exact tie resolves to the earlier epoch.
    return int(np.argmax(mean)) + 1, mean


def macro_f1(y_true, y_pred, n_classes: int) -> float:
    """Macro-F1 over a fixed class set, so epochs stay comparable."""
    return float(f1_score(
        np.asarray(y_true), np.asarray(y_pred),
        average="macro", labels=list(range(n_classes)), zero_division=0,
    ))


def classification_metrics(y_true, y_pred, n_classes: int) -> dict:
    """Point estimates at one checkpoint. Macro-F1 matches `macro_f1`."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))
    agreement = agreement_scores(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": macro_f1(y_true, y_pred, n_classes),
        "f1_weighted": float(f1_score(
            y_true, y_pred, average="weighted", labels=labels, zero_division=0,
        )),
        "mcc": agreement["mcc"],
        "kappa": agreement["kappa"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def run_nested_lodo(sources: list[str], fit_run, metric: str = "f1_macro") -> dict:
    """
    Run nested leave-one-dataset-out and choose the final training budget.

    `fit_run(train_sources, val_source, capture_epoch) -> dict` trains on
    `train_sources` for the common maximum and returns `curve`, the validation
    score named by `metric` after every epoch (macro-F1 by default; Stage 2
    passes its timestep macro-F1, `ts_f1_macro`). It must not use `val_source` to stop, to pick
    a checkpoint, or to change the learning-rate schedule.

    `capture_epoch` is None for an inner run. For an outer refit it is the
    epoch already chosen from that fold's two inner curves. The refit still
    trains to the common maximum and returns the full validation curve, but
    `metrics`, `y_true`, and `y_pred` must describe the checkpoint at
    `capture_epoch` only. That checkpoint is the reported outer score. The
    refit curve is kept for the later, separate choice of the final epoch.

    The final epoch averages the three two-dataset curves, one per held-out
    development dataset. It is the budget for a fresh fit on all three. This
    function does not train that model and does not see the test dataset.
    """
    sources = list(sources)
    plan = nested_lodo_schedule(sources)
    fold_results = []
    inner_curves: dict[str, list[float]] = {}
    development_curves: dict[str, list[float]] = {}
    outer_epochs: dict[str, int] = {}
    y_true_parts = []
    y_pred_parts = []
    max_epochs = None

    print(f"\n{'='*70}")
    print("  Nested leave-one-dataset-out epoch selection")
    print(f"  Development datasets: {sources}")
    print(f"{'='*70}")

    for fold in plan:
        outer = fold["outer"]
        refit = list(fold["refit_sources"])
        print(f"\n  -- Outer evaluation dataset: {outer} --")
        print(f"     Inner runs use only {refit}. {outer} is not an input.")

        curves = []
        for train_src, val_src in fold["inner_runs"]:
            if val_src in (train_src,) or train_src == outer or val_src == outer:
                raise ValueError(
                    f"inner run {train_src}->{val_src} touches outer dataset {outer}"
                )
            key = f"{train_src}->{val_src}"
            print(f"    Inner: train {train_src} -> validate {val_src}", flush=True)
            result = fit_run([train_src], val_src, None)
            curve = _curve_list(result["curve"])
            if max_epochs is None:
                max_epochs = len(curve)
            elif len(curve) != max_epochs:
                raise ValueError(
                    f"{key} recorded {len(curve)} epochs, expected {max_epochs}"
                )
            inner_curves[key] = curve
            curves.append(curve)

        epoch, mean_curve = select_epoch(curves)
        outer_epochs[outer] = epoch
        detail = ", ".join(
            f"{train_src}->{val_src}={curve[epoch - 1]:.4f}"
            for (train_src, val_src), curve in zip(fold["inner_runs"], curves)
        )
        print(f"    Selected epoch {epoch} "
              f"(mean {metric} {mean_curve[epoch - 1]:.4f}; {detail})")

        if outer in refit:
            raise ValueError(f"refit for {outer} includes the outer dataset")
        print(f"    Refit on {refit} for {max_epochs} epochs. "
              f"Read the epoch-{epoch} checkpoint for the {outer} score. "
              f"{outer} does not choose the epoch or the learning rate.",
              flush=True)
        result = fit_run(refit, outer, epoch)
        dev_curve = _curve_list(result["curve"])
        if len(dev_curve) != max_epochs:
            raise ValueError(
                f"{outer} development curve has {len(dev_curve)} epochs, "
                f"expected {max_epochs}"
            )
        for required in ("metrics", "y_true", "y_pred", "n_train", "n_val"):
            if required not in result:
                raise KeyError(f"refit on {refit} did not return {required!r}")
        if metric not in result["metrics"]:
            raise KeyError(f"refit on {refit} returned no {metric!r} metric")
        reported = float(result["metrics"][metric])
        recorded = dev_curve[epoch - 1]
        if abs(reported - recorded) > 1e-6:
            raise RuntimeError(
                f"{outer} checkpoint {metric} {reported:.6f} does not match "
                f"the development curve at epoch {epoch} ({recorded:.6f}). "
                "The reported score has to be that checkpoint, not a "
                "checkpoint chosen from the outer dataset."
            )
        development_curves[outer] = dev_curve
        fold_results.append({
            "held_out_source": outer,
            "selected_epoch": epoch,
            "refit_sources": refit,
            "inner_runs": [f"{a}->{b}" for a, b in fold["inner_runs"]],
            "n_train": int(result["n_train"]),
            "n_val": int(result["n_val"]),
            **result["metrics"],
        })
        y_true_parts.append(np.asarray(result["y_true"]))
        y_pred_parts.append(np.asarray(result["y_pred"]))
        acc = result["metrics"].get("accuracy", result["metrics"].get("ts_accuracy"))
        acc_s = f"  acc {float(acc):.4f}" if acc is not None else ""
        print(f"    Outer {outer} @ epoch {epoch}: {metric} {reported:.4f}{acc_s}")

    if max_epochs is None:
        raise RuntimeError("no validation curves were recorded")
    final_epoch, mean_dev = select_epoch([development_curves[s] for s in sources])
    at_final = ", ".join(
        f"{s}={development_curves[s][final_epoch - 1]:.4f}" for s in sources
    )
    print(f"\n  Final epoch for a fresh fit on {list(sources)}: {final_epoch}")
    print(f"    Mean of the three two-dataset curves: "
          f"{mean_dev[final_epoch - 1]:.4f} ({at_final})")
    print("    This is separate from the outer-fold epochs above. "
          "The test dataset is not used.")

    selection = {
        "name": "nested_leave_one_dataset_out",
        "metric": metric,
        "max_epochs": int(max_epochs),
        "outer_epochs": outer_epochs,
        "final_epoch": int(final_epoch),
        "final_epoch_mean_score": float(mean_dev[final_epoch - 1]),
        "development_curves": development_curves,
        "inner_curves": inner_curves,
        "mean_development_curve": [float(x) for x in mean_dev],
    }
    return {
        "fold_results": fold_results,
        "selection": selection,
        "y_true": np.concatenate(y_true_parts),
        "y_pred": np.concatenate(y_pred_parts),
    }


def compute_median_epoch(best_epochs: list[int]) -> int:
    """Compute the median best epoch from CV folds, rounded to nearest int."""
    return int(np.median(best_epochs))


def decay_cumulative(sequences: list, indices: list, gamma: float) -> list:
    """
    Replace monotonic cumulative feature columns with an exponentially decayed
    (leaky) accumulator, so they reflect recent rather than whole-session
    accumulation. For each listed column c, recover per-step increments from the
    stored cumulative series and re-accumulate with decay:
        d_t = gamma * d_{t-1} + (C_t - C_{t-1}),   d_0 = C_0.
    gamma = 1.0 leaves the features unchanged (the original cumulative series).
    """
    if gamma >= 1.0 or not indices:
        return sequences
    out = []
    for s in sequences:
        s = np.asarray(s, dtype=float).copy()
        for c in indices:
            col = s[:, c]
            deltas = np.empty_like(col)
            deltas[0] = col[0]
            deltas[1:] = np.diff(col)
            acc = 0.0
            for t in range(len(col)):
                acc = gamma * acc + deltas[t]
                col[t] = acc
            s[:, c] = col
        out.append(s)
    return out


def standardize_per_source(X: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """
    Standardize summary-feature rows using statistics computed within each
    source separately (Option A). Each source is centered to zero mean and unit
    variance using only its own rows, which removes source-specific offsets that
    do not transfer across sources. Transductive and leakage-free: the held-out
    / test source self-normalizes from its own features, no labels involved.
    """
    X = np.asarray(X, dtype=float).copy()
    sources = np.asarray(sources)
    for s in np.unique(sources):
        m = sources == s
        mu = X[m].mean(axis=0)
        sd = X[m].std(axis=0)
        sd[sd < 1e-8] = 1.0
        X[m] = (X[m] - mu) / sd
    return X


def print_loso_summary(fold_results: list[dict], metric_keys: list[str]):
    """Print formatted LOSO CV summary with per-fold breakdown."""
    print(f"\n{'='*70}")
    print(f"  LOSO Cross-Validation Summary")
    print(f"{'='*70}")

    for key in metric_keys:
        values = [r[key] for r in fold_results if key in r]
        if values:
            print(f"  {key:25s}: {np.mean(values):.4f} +/- {np.std(values):.4f}")

    print(f"\n  Per-fold breakdown:")
    for r in fold_results:
        source = r.get("held_out_source", "?")
        parts = [f"{key}={r[key]:.4f}" for key in metric_keys if key in r]
        epoch_info = ""
        if "selected_epoch" in r:
            epoch_info = f"  selected_epoch={r['selected_epoch']}"
        elif "best_epoch" in r:
            epoch_info = f"  best_epoch={r['best_epoch']}"
        elif "best_n_estimators" in r:
            epoch_info = f"  best_n_estimators={r['best_n_estimators']}"
        size_info = f"  (train={r.get('n_train', '?')}, val={r.get('n_val', '?')})"
        print(f"    {source:12s}: {', '.join(parts)}{epoch_info}{size_info}")

    if "selected_epoch" in fold_results[0]:
        epochs = [r["selected_epoch"] for r in fold_results]
        print(f"\n  Outer-fold epochs (chosen on the inner curves only): {epochs}")
    else:
        epoch_key = "best_epoch" if "best_epoch" in fold_results[0] else "best_n_estimators"
        if all(epoch_key in r for r in fold_results):
            epochs = [r[epoch_key] for r in fold_results]
            median_ep = compute_median_epoch(epochs)
            print(f"\n  {epoch_key}s: {epochs} -> median: {median_ep}")


def save_cv_checkpoint(path, fold_results: list[dict], model_config: dict,
                       extra: dict | None = None, selection: dict | None = None):
    """Save cross-validation results to a pickle checkpoint.

    `selection` is the nested leave-one-dataset-out record. When it is
    present, the budget for a later full fit is `final_epoch` (the mean of
    the two-dataset development curves), not a median of outer-fold epochs.
    """
    ckpt = {
        "mode": "nested_lodo" if selection else "loso_cv",
        "fold_results": fold_results,
        "model_config": model_config,
    }
    if selection is not None:
        ckpt["selection"] = selection
        ckpt["final_epoch"] = int(selection["final_epoch"])
        ckpt["outer_epochs"] = dict(selection["outer_epochs"])
    elif fold_results and (
        "best_epoch" in fold_results[0] or "best_n_estimators" in fold_results[0]
    ):
        epoch_key = "best_epoch" if "best_epoch" in fold_results[0] else "best_n_estimators"
        epochs = [r[epoch_key] for r in fold_results]
        ckpt[epoch_key + "s"] = epochs
        ckpt["median_epoch"] = compute_median_epoch(epochs)
    if extra:
        ckpt.update(extra)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(ckpt, f)
    kind = "nested epoch-selection" if selection else "LOSO CV"
    print(f"  Saved {kind} checkpoint to {path}")


def load_cv_checkpoint(path) -> dict:
    """Load a LOSO CV checkpoint."""
    with open(path, "rb") as f:
        return pickle.load(f)


def save_test_epoch_log(
    log_entries: list[dict],
    model_name: str,
    output_dir: str | Path,
) -> Path:
    """Save per-epoch test metrics as a separate JSON file."""
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"test_epoch_log_{model_name}_{date_str}.json"
    path = Path(output_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(
            {
                "model": model_name,
                "description": (
                    "Per-epoch test set metrics (informational only, "
                    "not used for model selection)"
                ),
                "epochs": log_entries,
            },
            f,
            indent=2,
        )
    print(f"  Saved test epoch log to {path}")
    return path


def write_cv_json(path, fold_results: list[dict], model: str, label_scheme: str,
                  normalize: str, seed: int, ablation: dict | None = None,
                  metric_keys: list[str] | None = None,
                  selection: dict | None = None):
    """Write a machine-readable LOSO CV summary (for ablation orchestration)."""
    if metric_keys is None:
        metric_keys = ["accuracy", "f1_macro", "f1_weighted"]
    summary = {}
    for k in metric_keys:
        vals = [r[k] for r in fold_results if k in r]
        if vals:
            summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    # Aggregate the per-fold confusion matrices (folds partition the val data).
    agg_cm = None
    if fold_results and "confusion_matrix" in fold_results[0]:
        agg = np.array(fold_results[0]["confusion_matrix"])
        for r in fold_results[1:]:
            agg = agg + np.array(r["confusion_matrix"])
        agg_cm = agg.tolist()

    obj = {
        "model": model,
        "label_scheme": label_scheme,
        "normalize": normalize,
        "seed": seed,
        "ablation": ablation or {},
        "fold_results": fold_results,
        "summary": summary,
        "confusion_matrix_aggregated": agg_cm,
    }
    if selection is not None:
        obj["epoch_selection"] = selection
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"  Wrote CV summary JSON to {path}")


def save_test_results(output_dir, name: str, payload: dict):
    """Persist final held-out test metrics + confusion matrix as JSON."""
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / f"test_results_{name}_{date_str}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Saved test results to {path}")
    return path


def resolve_n_epochs(args, fold_results: list[dict] | None = None,
                     selection: dict | None = None) -> int:
    """
    Training budget for a fresh fit on all development datasets.

    Priority:
      1. --fixed-epochs / --fixed-iterations
      2. nested leave-one-dataset-out `final_epoch` (mean of the two-dataset
         development curves), from `selection` or a CV checkpoint
      3. legacy median of per-fold early-stopping epochs
    """
    fixed = getattr(args, "fixed_epochs", None)
    if fixed is None:
        fixed = getattr(args, "fixed_iterations", None)
    if fixed is not None:
        return int(fixed)

    if selection is not None and selection.get("final_epoch") is not None:
        return int(selection["final_epoch"])

    if getattr(args, "cv_checkpoint", None):
        ckpt = load_cv_checkpoint(args.cv_checkpoint)
        if ckpt.get("final_epoch") is not None:
            return int(ckpt["final_epoch"])
        if ckpt.get("median_epoch") is not None:
            return int(ckpt["median_epoch"])
        raise ValueError(
            f"{args.cv_checkpoint} has no final_epoch or median_epoch"
        )

    if fold_results:
        if "best_epoch" in fold_results[0]:
            return compute_median_epoch([r["best_epoch"] for r in fold_results])
        if "best_n_estimators" in fold_results[0]:
            return compute_median_epoch([r["best_n_estimators"] for r in fold_results])

    raise ValueError(
        "Full mode requires one of: --fixed-epochs/--fixed-iterations, "
        "--cv-checkpoint, or running in 'both' mode"
    )
