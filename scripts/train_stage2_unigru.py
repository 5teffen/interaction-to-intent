"""
Stage 2: UniGRU + CRF for Per-Timestep Task Prediction
=======================================================
Predicts the active atomic task at each timestep of a composed exploration session.

Supports Variant A (24-dim, raw concatenation — per-source pre-composed)
and Variant B (15-dim, feature stitching — composed on-the-fly from atomics).

The epoch budget is chosen by nested leave-one-dataset-out on the three
development datasets, exactly as in Stage 1 (src.training.run_nested_lodo),
selecting on validation timestep macro-F1 with a constant learning rate and
no early stopping. The recipes test set is scored once, after a fresh fit on
all three development datasets for the chosen epoch.

Modes:
    cv    — nested selection only; writes outer scores and the final epoch
    full  — fresh fit for a given/selected epoch, then one test evaluation
    both  — cv then full

Usage:
    # LOSO CV on Variant A
    python train_stage2_unigru.py --variant A --data-dir data/processed/ \
        --save-model checkpoints/

    # Full training from CV checkpoint
    python train_stage2_unigru.py --variant A --data-dir data/processed/ \
        --mode full --test-data test_stage2_variantA.pkl \
        --cv-checkpoint checkpoints/stage2_A_loso_cv.pkl \
        --save-model checkpoints/

    # Both in one run
    python train_stage2_unigru.py --variant B --data-dir data/processed/ \
        --mode both --test-data test_stage2_variantB.pkl \
        --save-model checkpoints/
"""

import os
# Let unsupported CRF ops fall back to CPU instead of crashing an overnight run.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import pickle
import sys
import numpy as np
from collections import Counter
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
)

import src.constants as C
from src.constants import N_CLASSES, TASK_SHORT, TASK_LABEL_MAP, TRAIN_DATASETS
from src.constants import get_label_scheme, TEMPORAL_FEATURE_NAMES, CUMULATIVE_FEATURE_NAMES
from src.models.stage2 import UniGRU_CRF
from src.datasets import (
    TimestepLabelDataset, collate_timesteps as collate_fn,
    compute_feature_stats, normalize_sequences,
    normalize_sequences_per_source, normalize_sequences_per_session,
)
from src.metrics import (
    segment_f1 as compute_segment_f1, boundary_f1 as compute_boundary_f1,
    agreement_scores, metric_bundle, format_bundle,
)
from src.compose import stitch_feature_matrices, generate_sessions_any
from src.training import (
    print_loso_summary, save_cv_checkpoint, run_nested_lodo,
    save_test_epoch_log, resolve_n_epochs, write_cv_json, save_test_results,
    decay_cumulative,
)


# Score recorded every epoch on the validation source and averaged across runs
# to choose the epoch. Same definition as `ts_f1_macro` in the reported metrics.
SELECTION_METRIC = "ts_f1_macro"


def _ts_macro_f1(true_list, preds_list) -> float:
    return float(f1_score(np.concatenate(true_list), np.concatenate(preds_list),
                          average="macro"))


def _cumulative_indices():
    """Canonical column indices of the monotonic cumulative temporal features."""
    return [TEMPORAL_FEATURE_NAMES.index(n) for n in CUMULATIVE_FEATURE_NAMES]


class _Tee:
    """Duplicate stdout to a log file for overnight runs."""
    def __init__(self, stream, path):
        self.stream = stream
        self.log = open(path, "a", buffering=1)

    def write(self, data):
        self.stream.write(data)
        self.log.write(data)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def close(self):
        self.log.close()

    def __del__(self):
        try:
            self.log.close()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _normalize_split(seqs, sources, args, variant):
    """Apply the chosen normalization to a list of sessions.

    Returns (normalized_seqs, mean, std). mean/std are None unless global.
    Per-source applies for Variant A (one source per session); Variant B
    sessions mix sources, so per-source falls back to per-session.
    """
    if args.normalize == "per-source":
        if variant == "A" and sources is not None:
            return normalize_sequences_per_source(seqs, np.asarray(sources)), None, None
        return normalize_sequences_per_session(seqs), None, None
    mean, std = compute_feature_stats(seqs)
    return normalize_sequences(seqs, mean, std), mean, std


def _save_cv_progress(args, variant, fold_results, input_dim, feature_names, task_map,
                      selection=None):
    """Write the nested-LOSO CV checkpoint (fold results + epoch selection)."""
    save_dir = Path(args.save_model)
    save_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    cv_path = save_dir / f"stage2_{variant}_{args.label_scheme}_loso_cv_{date_str}.pkl"
    save_cv_checkpoint(cv_path, fold_results, model_config={
        "input_dim": input_dim, "hidden_dim": args.hidden_dim,
        "num_classes": N_CLASSES, "dropout": args.dropout,
    }, extra={
        "variant": variant, "feature_names": feature_names,
        "task_label_map": task_map, "label_scheme": args.label_scheme,
        "normalize": args.normalize, "lr_schedule": "constant",
    }, selection=selection)


def _save_full_model(args, variant, model, mean, std, feature_names, task_map,
                     input_dim, n_epochs, filename):
    """Write a full-training model checkpoint (used for periodic + final saves)."""
    save_dir = Path(args.save_model)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_obj = {
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "feature_mean": mean, "feature_std": std,
        "feature_names": feature_names, "task_label_map": task_map,
        "variant": variant, "model_type": "UniGRU+CRF",
        "label_scheme": args.label_scheme, "normalize": args.normalize,
        "model_config": {
            "input_dim": input_dim, "hidden_dim": args.hidden_dim,
            "num_classes": N_CLASSES, "dropout": args.dropout,
        },
        "mode": "full", "n_epochs": n_epochs,
    }
    path = save_dir / filename
    torch.save(save_obj, path)
    return path


# ── Training / Evaluation helpers ────────────────────────────────────────────

def train_crf_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, n_batches = 0.0, 0
    for x, y, lengths in loader:
        x, y, lengths = x.to(device), y.to(device), lengths.to(device)
        optimizer.zero_grad()
        loss = model(x, y, lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_crf(model, loader, device):
    model.eval()
    all_preds, all_true = [], []
    for x, y, lengths in loader:
        x, lengths = x.to(device), lengths.to(device)
        decoded = model.decode(x, lengths)
        for i, length in enumerate(lengths):
            l = length.item()
            all_preds.append(np.array(decoded[i][:l]))
            all_true.append(y[i][:l].numpy())
    return all_preds, all_true


def _compute_all_metrics(preds_list, true_list, boundary_tolerance=3):
    """Compute all Stage 2 metrics from per-session prediction lists."""
    preds_flat = np.concatenate(preds_list)
    true_flat = np.concatenate(true_list)
    ts_acc = accuracy_score(true_flat, preds_flat)
    ts_f1_m = _ts_macro_f1(true_list, preds_list)
    ts_f1_w = f1_score(true_flat, preds_flat, average="weighted")
    seg_f1 = compute_segment_f1(true_list, preds_list, n_classes=N_CLASSES)
    bnd = compute_boundary_f1(true_list, preds_list, tolerance=boundary_tolerance)
    agr = agreement_scores(true_flat, preds_flat)
    return {
        "ts_accuracy": ts_acc, "ts_f1_macro": ts_f1_m, "ts_f1_weighted": ts_f1_w,
        "segment_f1": seg_f1, "boundary_f1": bnd["f1"],
        "boundary_precision": bnd["precision"], "boundary_recall": bnd["recall"],
        "mcc": agr["mcc"], "kappa": agr["kappa"],
    }


# ── Data loading ─────────────────────────────────────────────────────────────

def load_variant_a_per_source(data_dir: Path) -> dict[str, dict]:
    """Load per-source Variant A pkl files. Returns {source: data_dict}."""
    source_data = {}
    for source in TRAIN_DATASETS:
        path = data_dir / f"stage2_varA_{source}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                source_data[source] = pickle.load(f)
    return source_data


def load_variant_b_atomics(data_dir: Path) -> dict:
    """Load Variant B atomics pkl."""
    path = data_dir / "stage2_varB_atomics.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def compose_sessions_from_atomics(
    atomic_seqs, atomic_labels, n_sessions, min_tasks, max_tasks, rng,
):
    """Compose Variant B sessions from atomic feature matrices."""
    session_indices = generate_sessions_any(
        len(atomic_seqs), n_sessions, (min_tasks, max_tasks), rng,
    )
    sequences, labels = [], []
    for indices in session_indices:
        matrices = [atomic_seqs[idx] for idx in indices]
        task_types = [atomic_labels[idx] for idx in indices]
        stitched = stitch_feature_matrices(matrices)
        ts_labels = np.concatenate(
            [[t] * m.shape[0] for m, t in zip(matrices, task_types)]
        ).astype(np.int64)
        sequences.append(stitched)
        labels.append(ts_labels)
    return sequences, labels


# ── Nested leave-one-dataset-out ─────────────────────────────────────────────

def _load_cv_data(variant, data_dir, args, scheme):
    """Load and label-remap the development data once for every nested run."""
    if variant == "A":
        source_data = load_variant_a_per_source(data_dir)
        if not source_data:
            raise FileNotFoundError(f"No per-source Variant A files in {data_dir}")
        input_dim = next(iter(source_data.values()))["sequences"][0].shape[1]
        feature_names = next(iter(source_data.values()))["feature_names"]
        # Remap per-timestep label arrays to the active scheme.
        for src in source_data:
            source_data[src]["labels"] = [
                scheme["remap"](l) for l in source_data[src]["labels"]
            ]
        # Decay cumulative features so they stay task-local within a session.
        if args.decay < 1.0:
            cum_idx = _cumulative_indices()
            for src in source_data:
                source_data[src]["sequences"] = decay_cumulative(
                    source_data[src]["sequences"], cum_idx, args.decay)
        return {"source_data": source_data}, input_dim, feature_names

    atomics = load_variant_b_atomics(data_dir)
    input_dim = atomics["sequences"][0].shape[1]
    feature_names = atomics["feature_names"]
    # Remap atomic (scalar) labels before composing sessions.
    atomics["labels"] = scheme["remap"](atomics["labels"])
    atomics["datasets"] = np.array([m["dataset"] for m in atomics["metadata"]])
    return {"atomics": atomics}, input_dim, feature_names


def _split_sessions(variant, data, train_sources, val_source, args):
    """
    Sessions for one nested run: train on `train_sources`, validate on
    `val_source`. Variant A uses the pre-composed per-source sessions.
    Variant B composes sessions from the atomics of each side separately, with
    a generator keyed on the split, so the same split always gets the same
    sessions and no session mixes the two sides. As in Variant A, training
    gets n_sessions per training source and validation gets n_sessions.
    """
    if variant == "A":
        sd = data["source_data"]
        missing = [s for s in [*train_sources, val_source] if s not in sd]
        if missing:
            raise FileNotFoundError(f"No Variant A sessions for {missing}")
        train_seqs, train_labels, train_src = [], [], []
        for src in train_sources:
            train_seqs.extend(sd[src]["sequences"])
            train_labels.extend(sd[src]["labels"])
            train_src.extend([src] * len(sd[src]["sequences"]))
        val_seqs = list(sd[val_source]["sequences"])
        val_labels = list(sd[val_source]["labels"])
        return (train_seqs, train_labels, np.array(train_src),
                val_seqs, val_labels, np.array([val_source] * len(val_seqs)))

    atomics = data["atomics"]
    ds = atomics["datasets"]
    key = [args.seed,
           *sorted(TRAIN_DATASETS.index(s) for s in train_sources),
           10 + TRAIN_DATASETS.index(val_source)]
    rng = np.random.default_rng(key)
    tr_idx = np.where(np.isin(ds, list(train_sources)))[0]
    va_idx = np.where(ds == val_source)[0]
    train_seqs, train_labels = compose_sessions_from_atomics(
        [atomics["sequences"][i] for i in tr_idx],
        [atomics["labels"][i] for i in tr_idx],
        args.n_sessions * len(train_sources), args.min_tasks, args.max_tasks, rng,
    )
    val_seqs, val_labels = compose_sessions_from_atomics(
        [atomics["sequences"][i] for i in va_idx],
        [atomics["labels"][i] for i in va_idx],
        args.n_sessions, args.min_tasks, args.max_tasks, rng,
    )
    return train_seqs, train_labels, None, val_seqs, val_labels, None


def run_nested_cv(variant, data_dir, args, scheme, device, pin_memory, num_workers):
    """
    Nested leave-one-dataset-out, as in Stage 1. Six one-dataset runs choose
    each outer dataset's epoch; three two-dataset runs, trained to the same
    maximum, supply the outer scores at those epochs and the curves that
    choose the final epoch. Constant learning rate, no early stopping: the
    validation source only records timestep macro-F1 (SELECTION_METRIC).
    """
    model_name = "UniGRU+CRF"
    print(f"\n{'='*70}")
    print(f"  Nested LOSO | {model_name} | Variant {variant} | "
          f"common maximum: {args.epochs} epochs")
    print(f"  Learning rate is constant. Validation {SELECTION_METRIC} is recorded only.")
    print(f"{'='*70}")

    task_map = scheme["label_map"]
    data, input_dim, feature_names = _load_cv_data(variant, data_dir, args, scheme)

    def fit_run(train_sources, val_source, capture_epoch):
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        (train_seqs, train_labels, train_src,
         val_seqs, val_labels, val_src) = _split_sessions(
            variant, data, train_sources, val_source, args)
        if not train_seqs or not val_seqs:
            raise ValueError(f"empty split train={list(train_sources)} val={val_source}")
        print(f"      Train: {len(train_seqs)} sessions from {list(train_sources)}  "
              f"Val: {len(val_seqs)} sessions from [{val_source}]", flush=True)

        train_norm, _, _ = _normalize_split(train_seqs, train_src, args, variant)
        val_norm, _, _ = _normalize_split(val_seqs, val_src, args, variant)
        train_loader = DataLoader(
            TimestepLabelDataset(train_norm, train_labels),
            batch_size=args.batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
        )
        # Own generator: the per-epoch validation pass must not draw on the
        # global torch RNG, or scoring would shift the training stream and the
        # epoch-E checkpoint would not match a fresh E-epoch run.
        val_loader = DataLoader(
            TimestepLabelDataset(val_norm, val_labels),
            batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
            generator=torch.Generator(),
        )

        model = UniGRU_CRF(
            input_dim=input_dim, hidden_dim=args.hidden_dim,
            num_classes=N_CLASSES, dropout=args.dropout,
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        )
        if capture_epoch is not None and not (1 <= capture_epoch <= args.epochs):
            raise ValueError(f"capture_epoch {capture_epoch} is outside 1..{args.epochs}")

        curve, captured, captured_state = [], None, None
        for epoch in range(args.epochs):
            train_loss = train_crf_one_epoch(model, train_loader, optimizer, device)
            preds_list, true_list = evaluate_crf(model, val_loader, device)
            score = _ts_macro_f1(true_list, preds_list)
            curve.append(score)
            step = epoch + 1
            if step == capture_epoch:
                captured = (preds_list, true_list)
                captured_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
            if step % 5 == 0 or step == args.epochs or step == capture_epoch:
                print(f"      epoch {step:3d}/{args.epochs}: loss={train_loss:.4f}  "
                      f"val_{SELECTION_METRIC}={score:.4f}", flush=True)

        out = {"curve": curve, "n_train": len(train_seqs), "n_val": len(val_seqs)}
        if capture_epoch is not None:
            preds_list, true_list = captured
            metrics = _compute_all_metrics(preds_list, true_list, args.boundary_tolerance)
            metrics = {k: float(v) for k, v in metrics.items()}
            y_true, y_pred = np.concatenate(true_list), np.concatenate(preds_list)
            metrics["confusion_matrix"] = confusion_matrix(
                y_true, y_pred, labels=list(range(N_CLASSES))).tolist()
            out.update(metrics=metrics, y_true=y_true, y_pred=y_pred)
            if args.save_model:
                fold_ckpt = (Path(args.save_model) /
                             f"stage2_{variant}_{args.label_scheme}_fold-{val_source}.pt")
                fold_ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state": captured_state,
                            "held_out_source": val_source,
                            "selected_epoch": capture_epoch,
                            "model_config": {"input_dim": input_dim,
                                             "hidden_dim": args.hidden_dim,
                                             "num_classes": N_CLASSES,
                                             "dropout": args.dropout}},
                           fold_ckpt)
        return out

    result = run_nested_lodo(list(TRAIN_DATASETS), fit_run, metric=SELECTION_METRIC)
    fold_results = result["fold_results"]
    selection = result["selection"]

    print_loso_summary(fold_results, [
        "ts_accuracy", "ts_f1_macro", "segment_f1", "boundary_f1", "mcc", "kappa",
    ])
    print(f"\n  Fresh-fit epoch (mean of the two-dataset curves): "
          f"{selection['final_epoch']}")

    all_true, all_preds = result["y_true"], result["y_pred"]
    bundle = metric_bundle(all_true, all_preds, n_classes=N_CLASSES, n_boot=2000)
    print(f"\n  Chance-corrected agreement (timestep, outer checkpoints, 95% CI):")
    print(f"    {format_bundle(bundle, keys=['mcc', 'kappa', 'balanced_accuracy'])}")

    target_names = [task_map[i] for i in range(N_CLASSES)]
    print(f"\n  Per-Timestep Classification Report (outer checkpoints aggregated):")
    print(classification_report(all_true, all_preds, labels=list(range(N_CLASSES)),
                                target_names=target_names, digits=4, zero_division=0))

    cm = confusion_matrix(all_true, all_preds, labels=list(range(N_CLASSES)))
    print("  Confusion Matrix:")
    print(f"  {'':>10s}  " + "  ".join(f"{s:>7s}" for s in TASK_SHORT))
    for i, row in enumerate(cm):
        print(f"  {TASK_SHORT[i]:>10s}  " + "  ".join(f"{v:7d}" for v in row))

    if args.save_model:
        _save_cv_progress(args, variant, fold_results, input_dim, feature_names,
                          task_map, selection=selection)

    return fold_results, selection, input_dim, feature_names, task_map


# ── Full Training + Test Evaluation ──────────────────────────────────────────

def run_full_training(variant, data_dir, n_epochs, test_data, input_dim,
                      feature_names, task_map, args, scheme, device, pin_memory,
                      num_workers):
    model_name = "UniGRU+CRF"
    print(f"\n{'='*70}")
    print(f"  Full Training | {model_name} | Variant {variant} | epochs={n_epochs}")
    print(f"{'='*70}")

    task_map = scheme["label_map"]
    all_src = None
    if variant == "A":
        source_data = load_variant_a_per_source(data_dir)
        all_seqs, all_labels, all_src = [], [], []
        for src in TRAIN_DATASETS:
            if src in source_data:
                seqs = source_data[src]["sequences"]
                all_seqs.extend(seqs)
                all_labels.extend([scheme["remap"](l) for l in source_data[src]["labels"]])
                all_src.extend([src] * len(seqs))
        all_src = np.array(all_src)
        if args.decay < 1.0:
            all_seqs = decay_cumulative(all_seqs, _cumulative_indices(), args.decay)
        if input_dim is None:
            input_dim = all_seqs[0].shape[1]
            feature_names = source_data[TRAIN_DATASETS[0]]["feature_names"]
    else:
        atomics = load_variant_b_atomics(data_dir)
        if input_dim is None:
            input_dim = atomics["sequences"][0].shape[1]
            feature_names = atomics["feature_names"]
        atomics["labels"] = scheme["remap"](atomics["labels"])
        rng = np.random.default_rng(args.seed + 100)
        # Match Variant A: A composes args.n_sessions per source, so full
        # training over all sources uses n_sessions x #sources sessions.
        n_full_sessions = args.n_sessions * len(TRAIN_DATASETS)
        all_seqs, all_labels = compose_sessions_from_atomics(
            atomics["sequences"], atomics["labels"],
            n_full_sessions, args.min_tasks, args.max_tasks, rng,
        )

    print(f"  Train: {len(all_seqs)} sessions")

    all_seqs_norm, mean, std = _normalize_split(all_seqs, all_src, args, variant)

    train_dataset = TimestepLabelDataset(all_seqs_norm, all_labels)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
    )

    test_loader = None
    if test_data is not None:
        test_labels = [scheme["remap"](l) for l in test_data["labels"]]
        if variant == "A" and args.decay < 1.0:
            test_data["sequences"] = decay_cumulative(
                test_data["sequences"], _cumulative_indices(), args.decay)
        if args.normalize == "per-source":
            if variant == "A" and test_data.get("metadata") is not None \
                    and "dataset" in test_data["metadata"][0]:
                test_src = np.array([m["dataset"] for m in test_data["metadata"]])
                test_seqs_norm = normalize_sequences_per_source(test_data["sequences"], test_src)
            else:
                test_seqs_norm = normalize_sequences_per_session(test_data["sequences"])
        else:
            test_seqs_norm = normalize_sequences(test_data["sequences"], mean, std)
        test_dataset = TimestepLabelDataset(test_seqs_norm, test_labels)
        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
        )
        print(f"  Test: {len(test_data['sequences'])} sessions")

    model = UniGRU_CRF(
        input_dim=input_dim, hidden_dim=args.hidden_dim,
        num_classes=N_CLASSES, dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    # Constant learning rate, matching the nested runs that chose n_epochs.
    # The test set is decoded for logging only; it does not stop or steer training.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    test_epoch_log = []

    for epoch in range(n_epochs):
        train_loss = train_crf_one_epoch(model, train_loader, optimizer, device)

        log_line = f"    Epoch {epoch+1:3d}/{n_epochs}: loss={train_loss:.4f}"

        # Test decode is expensive; only run it every --eval-every epochs
        # (and on the final epoch). It is informational only.
        is_last = epoch == n_epochs - 1
        do_eval = test_loader is not None and (
            (epoch + 1) % args.eval_every == 0 or epoch == 0 or is_last
        )
        if do_eval:
            preds_list, true_list = evaluate_crf(model, test_loader, device)
            metrics = _compute_all_metrics(preds_list, true_list, args.boundary_tolerance)
            test_epoch_log.append({
                "epoch": epoch + 1,
                "ts_accuracy": float(metrics["ts_accuracy"]),
                "ts_f1_macro": float(metrics["ts_f1_macro"]),
                "segment_f1": float(metrics["segment_f1"]),
                "boundary_f1": float(metrics["boundary_f1"]),
            })
            log_line += (f"  ts_acc={metrics['ts_accuracy']:.4f}  "
                         f"ts_f1={metrics['ts_f1_macro']:.4f}  "
                         f"seg_f1={metrics['segment_f1']:.4f}")

        log_line += f"  lr={optimizer.param_groups[0]['lr']:.6f}"
        if do_eval or (epoch + 1) % 5 == 0 or epoch == 0 or is_last:
            print(log_line, flush=True)

        # Crash-safety: periodic checkpoint so a late crash doesn't lose the model.
        if args.save_model and ((epoch + 1) % args.checkpoint_every == 0 or is_last):
            _save_full_model(args, variant, model, mean, std, feature_names,
                             task_map, input_dim, n_epochs,
                             f"stage2_{variant}_{args.label_scheme}_latest.pt")

    # Save per-epoch test log
    if test_epoch_log and args.save_model:
        save_test_epoch_log(test_epoch_log, f"stage2_{variant}_{args.label_scheme}",
                            args.save_model)

    # Final test evaluation
    if test_loader is not None:
        preds_list, true_list = evaluate_crf(model, test_loader, device)
        metrics = _compute_all_metrics(preds_list, true_list, args.boundary_tolerance)

        preds_flat = np.concatenate(preds_list)
        true_flat = np.concatenate(true_list)
        bundle = metric_bundle(true_flat, preds_flat, n_classes=N_CLASSES, n_boot=2000)

        print(f"\n  Final Test Results:")
        print(f"    Timestep acc:   {metrics['ts_accuracy']:.4f}")
        print(f"    Timestep F1:    {metrics['ts_f1_macro']:.4f}")
        print(f"    Segment F1:     {metrics['segment_f1']:.4f}")
        print(f"    Boundary F1:    {metrics['boundary_f1']:.4f}  "
              f"(P={metrics['boundary_precision']:.4f} R={metrics['boundary_recall']:.4f})")
        print(f"    Agreement (95% CI): "
              f"{format_bundle(bundle, keys=['mcc', 'kappa', 'balanced_accuracy'])}")

        target_names = [task_map[i] for i in range(N_CLASSES)]
        print(classification_report(true_flat, preds_flat,
                                    target_names=target_names, digits=4))

        cm = confusion_matrix(true_flat, preds_flat, labels=list(range(N_CLASSES)))
        print("  Confusion Matrix:")
        print(f"  {'':>10s}  " + "  ".join(f"{s:>7s}" for s in TASK_SHORT))
        for i, row in enumerate(cm):
            print(f"  {TASK_SHORT[i]:>10s}  " + "  ".join(f"{v:7d}" for v in row))

        if args.save_model:
            save_test_results(args.save_model, f"stage2_{variant}_{args.label_scheme}", {
                "model": "unigru_crf", "variant": variant,
                "label_scheme": args.label_scheme, "normalize": args.normalize,
                "ts_accuracy": float(metrics["ts_accuracy"]),
                "ts_f1_macro": float(metrics["ts_f1_macro"]),
                "ts_f1_weighted": float(metrics["ts_f1_weighted"]),
                "segment_f1": float(metrics["segment_f1"]),
                "boundary_f1": float(metrics["boundary_f1"]),
                "boundary_precision": float(metrics["boundary_precision"]),
                "boundary_recall": float(metrics["boundary_recall"]),
                "mcc": float(metrics["mcc"]), "kappa": float(metrics["kappa"]),
                "confusion_matrix": cm.tolist(), "confusion_level": "timestep",
                "labels": [task_map[i] for i in range(N_CLASSES)],
            })

    # Save final model
    if args.save_model:
        date_str = datetime.now().strftime("%Y%m%d")
        var_tag = "A_raw_concatenation" if variant == "A" else "B_feature_stitching"
        filename = f"stage2_{var_tag}_{args.label_scheme}_unigru_crf_{date_str}.pt"
        save_path = _save_full_model(
            args, var_tag, model, mean, std, feature_names, task_map,
            input_dim, n_epochs, filename,
        )
        print(f"  Saved model to {save_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stage 2: UniGRU + CRF Training")
    parser.add_argument("--variant", choices=["A", "B"], required=True,
                        help="A=raw concatenation, B=feature stitching")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Directory with processed data files")
    parser.add_argument("--test-data", type=str, default=None,
                        help="Path to test pkl (required for full mode)")
    parser.add_argument("--mode", choices=["cv", "full", "both"], default="cv",
                        help="cv=nested epoch selection, full=fresh fit+one test "
                             "evaluation, both=cv then full")
    parser.add_argument("--save-model", type=str, default=None,
                        help="Directory to save checkpoints")
    parser.add_argument("--cv-checkpoint", type=str, default=None,
                        help="Path to prior LOSO CV checkpoint (for full mode)")
    parser.add_argument("--fixed-epochs", type=int, default=None,
                        help="Override epoch count for full mode")

    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=80,
                        help="Common maximum epochs for every nested run (CV mode)")
    parser.add_argument("--patience", type=int, default=12,
                        help="Unused; kept for old command lines. Nested LOSO "
                             "does not early-stop.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--boundary-tolerance", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--decay", type=float, default=1.0,
                        help="Exponential decay for cumulative temporal features "
                             "(Variant A only). 1.0 disables it (default); decay did "
                             "not improve cross-source segment-F1 in our tests.")
    parser.add_argument("--n-sessions", type=int, default=2000,
                        help="Sessions to compose per fold (Variant B only)")
    parser.add_argument("--min-tasks", type=int, default=2)
    parser.add_argument("--max-tasks", type=int, default=5)

    parser.add_argument("--label-scheme", choices=["fine", "coarse"], default="fine",
                        help="fine=7 tasks, coarse=3 interaction groups")
    parser.add_argument("--normalize", choices=["global", "per-source"], default="global",
                        help="per-source: Variant A by source, Variant B per-session")
    parser.add_argument("--cv-json", type=str, default=None,
                        help="Write machine-readable LOSO CV summary to this path")
    parser.add_argument("--eval-every", type=int, default=5,
                        help="Full mode: decode the test set every N epochs (cost saver)")
    parser.add_argument("--checkpoint-every", type=int, default=10,
                        help="Full mode: save a latest-checkpoint every N epochs")
    parser.add_argument("--log-file", type=str, default=None,
                        help="Tee stdout to this file (for overnight runs)")
    args = parser.parse_args()

    if args.mode in ("full", "both") and args.test_data is None:
        parser.error("--test-data is required for full/both mode")
    if args.mode == "full" and args.cv_checkpoint is None and args.fixed_epochs is None:
        parser.error("--cv-checkpoint or --fixed-epochs required for full mode")

    if args.log_file:
        sys.stdout = _Tee(sys.stdout, args.log_file)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Activate label scheme: rebind module globals used by helpers/model.
    global N_CLASSES, TASK_LABEL_MAP, TASK_SHORT
    scheme = get_label_scheme(args.label_scheme)
    N_CLASSES = C.N_CLASSES = scheme["n_classes"]
    TASK_LABEL_MAP = C.TASK_LABEL_MAP = scheme["label_map"]
    TASK_SHORT = C.TASK_SHORT = scheme["short"]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )
    pin_memory = device.type == "cuda"
    num_workers = 0 if device.type in ("mps", "cpu") else 4
    print(f"Device: {device}  |  Variant: {args.variant}  |  "
          f"Label scheme: {args.label_scheme} ({N_CLASSES} classes)  |  "
          f"Normalize: {args.normalize}")

    data_dir = Path(args.data_dir)

    fold_results, selection = None, None
    input_dim, feature_names, task_map = None, None, None

    if args.mode in ("cv", "both"):
        fold_results, selection, input_dim, feature_names, task_map = run_nested_cv(
            args.variant, data_dir, args, scheme, device, pin_memory, num_workers,
        )
        if args.cv_json:
            write_cv_json(
                args.cv_json, fold_results, model=f"unigru_crf_{args.variant}",
                label_scheme=args.label_scheme, normalize=args.normalize, seed=args.seed,
                metric_keys=["ts_accuracy", "ts_f1_macro", "segment_f1",
                             "boundary_f1", "mcc", "kappa"],
                selection=selection,
            )

    if args.mode in ("full", "both"):
        n_epochs = resolve_n_epochs(args, fold_results, selection=selection)
        print(f"\n  Using n_epochs={n_epochs} for the fresh fit on all "
              f"development datasets")

        test_data = None
        if args.test_data:
            with open(args.test_data, "rb") as f:
                test_data = pickle.load(f)

        run_full_training(
            args.variant, data_dir, n_epochs, test_data, input_dim,
            feature_names, task_map, args, scheme, device, pin_memory, num_workers,
        )


if __name__ == "__main__":
    main()
