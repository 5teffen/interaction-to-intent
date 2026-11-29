"""
Stage 1: BiGRU on Temporal Features
====================================
Sequence-level classification using per-timestep feature trajectories.

The epoch budget is chosen by nested leave-one-dataset-out on the three
development datasets. `--epochs` is the common maximum every curve is run
to. Validation macro-F1 is recorded and never used to stop training or to
change the learning rate (the rate stays constant, so a checkpoint at epoch
E matches a fresh run of E epochs).

Modes:
    cv    — nested selection only; writes outer scores and the final epoch
    full  — fresh fit on all development datasets, then one test evaluation
    both  — cv, then the fresh fit for the epoch those development curves chose

Usage:
    python train_stage1_bigru.py --data train_temporal.pkl --save-model checkpoints/

    python train_stage1_bigru.py --data train_temporal.pkl --mode full \
        --test-data test_temporal.pkl --cv-checkpoint checkpoints/bigru_loso_cv.pkl \
        --save-model checkpoints/

    python train_stage1_bigru.py --data train_temporal.pkl --mode both \
        --test-data test_temporal.pkl --save-model checkpoints/
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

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

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report, confusion_matrix

import src.constants as C
from src.constants import N_CLASSES, TASK_SHORT, TASK_LABEL_MAP, TRAIN_DATASETS
from src.constants import (
    get_label_scheme, select_feature_indices, resolve_group_features,
    TEMPORAL_FEATURE_GROUPS,
)
from src.models.bigru import BiGRUClassifier, BiGRUAttentionClassifier
from src.datasets import (
    HoverSequenceDataset, AugmentableDataset, collate_sequences as collate_fn,
    compute_feature_stats, normalize_sequences, normalize_sequences_per_source,
)
from src.training import (
    print_loso_summary, save_cv_checkpoint, resolve_n_epochs, write_cv_json,
    save_test_results, run_nested_lodo, macro_f1, classification_metrics,
)
from src.metrics import metric_bundle, format_bundle


# ── Training / Evaluation helpers ────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, n_batches = 0.0, 0
    for x, y, lengths in loader:
        x, y, lengths = x.to(device), y.to(device), lengths.to(device)
        optimizer.zero_grad()
        logits = model(x, lengths)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_true = [], []
    for x, y, lengths in loader:
        x, lengths = x.to(device), lengths.to(device)
        logits = model(x, lengths)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_true.append(y.numpy())
    return np.concatenate(all_preds), np.concatenate(all_true)


# ── Nested leave-one-dataset-out ─────────────────────────────────────────────

def _seed_run(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _subset(sequences, labels, datasets, sources):
    """Rows whose dataset is in `sources`, in their original order."""
    idx = np.where(np.isin(datasets, list(sources)))[0]
    seqs = [sequences[i] for i in idx]
    return seqs, labels[idx], datasets[idx]


def _normalize_split(train_seqs, train_sources, val_seqs, val_sources, mode):
    """Fit normalization on the training sequences only."""
    if mode == "per-source":
        return (
            normalize_sequences_per_source(train_seqs, train_sources),
            normalize_sequences_per_source(val_seqs, val_sources),
        )
    mean, std = compute_feature_stats(train_seqs)
    return (
        normalize_sequences(train_seqs, mean, std),
        normalize_sequences(val_seqs, mean, std),
    )


def _make_model(args, input_dim, device):
    cls = BiGRUAttentionClassifier if args.attention else BiGRUClassifier
    return cls(
        input_dim=input_dim, hidden_dim=args.hidden_dim,
        num_classes=N_CLASSES, dropout=args.dropout,
    ).to(device)


def run_nested_cv(sequences, labels, datasets, input_dim, feature_names, task_map,
                  args, device, pin_memory, num_workers):
    """
    Six one-dataset runs choose the outer checkpoints. Three two-dataset runs,
    trained to the same maximum, supply those checkpoints and the curves that
    choose the final epoch. Learning rate is constant.
    """
    model_variant = "BiGRU+Attn" if args.attention else "BiGRU"
    print(f"\n  Model: {model_variant}  |  common maximum: {args.epochs} epochs")
    print("  Learning rate is constant. Validation macro-F1 is recorded only.")

    def fit_run(train_sources, val_source, capture_epoch):
        _seed_run(args.seed)
        train_seqs, train_labels, train_src = _subset(
            sequences, labels, datasets, train_sources,
        )
        val_seqs, val_labels, val_src = _subset(
            sequences, labels, datasets, [val_source],
        )
        if len(train_seqs) == 0 or len(val_seqs) == 0:
            raise ValueError(
                f"empty split train={list(train_sources)} val={val_source}"
            )
        print(f"      n_train={len(train_seqs)}  n_val={len(val_seqs)}  "
              f"val labels={dict(Counter(val_labels))}")

        train_norm, val_norm = _normalize_split(
            train_seqs, train_src, val_seqs, val_src, args.normalize,
        )
        if args.augment > 0:
            train_dataset = AugmentableDataset(
                train_norm, train_labels, augment_min_frac=args.augment,
            )
        else:
            train_dataset = HoverSequenceDataset(train_norm, train_labels)
        val_dataset = HoverSequenceDataset(val_norm, val_labels)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
        )
        # A dedicated generator keeps the per-epoch validation pass from
        # drawing on the global torch RNG (every DataLoader iterator draws a
        # base seed). Without it, scoring each epoch would shift the shuffle
        # and dropout streams, and the epoch-E checkpoint would no longer
        # match a fresh E-epoch run.
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
            generator=torch.Generator(),
        )

        class_counts = np.bincount(train_labels, minlength=N_CLASSES).astype(np.float32)
        class_counts[class_counts == 0] = 1.0
        class_weights = len(train_labels) / (N_CLASSES * class_counts)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        )
        model = _make_model(args, input_dim, device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        )

        curve = []
        captured = None
        max_epochs = args.epochs
        if capture_epoch is not None and not (1 <= capture_epoch <= max_epochs):
            raise ValueError(
                f"capture_epoch {capture_epoch} is outside 1..{max_epochs}"
            )

        for epoch in range(max_epochs):
            if args.augment > 0:
                train_dataset.train_mode()
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            preds, true = evaluate(model, val_loader, device)
            f1_m = macro_f1(true, preds, N_CLASSES)
            curve.append(f1_m)
            step = epoch + 1
            if capture_epoch is not None and step == capture_epoch:
                captured = (true, preds)
            if step % 10 == 0 or step == max_epochs or step == capture_epoch:
                print(f"      epoch {step:3d}/{max_epochs}: "
                      f"loss={train_loss:.4f}  val_macro_f1={f1_m:.4f}",
                      flush=True)

        out = {"curve": curve, "n_train": len(train_labels), "n_val": len(val_labels)}
        if capture_epoch is not None:
            if captured is None:
                raise RuntimeError(f"epoch {capture_epoch} was not captured")
            true, preds = captured
            out["y_true"] = true
            out["y_pred"] = preds
            out["metrics"] = classification_metrics(true, preds, N_CLASSES)
        return out

    result = run_nested_lodo(list(TRAIN_DATASETS), fit_run)
    fold_results = result["fold_results"]
    selection = result["selection"]

    print_loso_summary(fold_results,
                       ["accuracy", "f1_macro", "f1_weighted", "mcc", "kappa"])
    print(f"\n  Fresh-fit epoch (mean of the two-dataset curves): "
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
        suffix = "_attn" if args.attention else ""
        cv_path = save_dir / f"bigru_{args.label_scheme}{suffix}_loso_cv_{date_str}.pkl"
        save_cv_checkpoint(cv_path, fold_results, model_config={
            "input_dim": input_dim, "hidden_dim": args.hidden_dim,
            "num_classes": N_CLASSES, "dropout": args.dropout,
            "attention": args.attention,
            "lr_schedule": "constant",
        }, extra={
            "feature_names": feature_names,
            "task_label_map": task_map,
        }, selection=selection)

    return fold_results, selection


# ── Full Training + Test Evaluation ──────────────────────────────────────────

def run_full_training(sequences, labels, train_sources, n_epochs, test_data,
                      input_dim, feature_names, task_map, args, device,
                      pin_memory, num_workers):
    model_variant = "BiGRU+Attn" if args.attention else "BiGRU"
    print(f"\n{'='*70}")
    print(f"  Full Training | {model_variant} | epochs={n_epochs}")
    print(f"{'='*70}")

    # Fresh fit on every development dataset, for the epoch chosen from the
    # two-dataset development curves. Constant learning rate, matching the
    # runs that produced those curves. The test set is scored once, after
    # this loop, and is not used to train or to choose the epoch.
    _seed_run(args.seed)
    if args.normalize == "per-source":
        mean, std = None, None
        all_seqs_norm = normalize_sequences_per_source(sequences, train_sources)
    else:
        mean, std = compute_feature_stats(sequences)
        all_seqs_norm = normalize_sequences(sequences, mean, std)

    # Same training data pipeline as the nested runs that chose n_epochs.
    if args.augment > 0:
        train_dataset = AugmentableDataset(
            all_seqs_norm, labels, augment_min_frac=args.augment,
        )
    else:
        train_dataset = HoverSequenceDataset(all_seqs_norm, labels)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
    )

    test_loader = None
    if test_data is not None:
        if args.normalize == "per-source":
            test_sources = np.array([m["dataset"] for m in test_data["metadata"]])
            test_seqs_norm = normalize_sequences_per_source(test_data["sequences"], test_sources)
        else:
            test_seqs_norm = normalize_sequences(test_data["sequences"], mean, std)
        test_dataset = HoverSequenceDataset(test_seqs_norm, test_data["labels"])
        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
        )
        print(f"  Train: {len(labels)} seqs | Test: {len(test_data['labels'])} seqs")

    cls = BiGRUAttentionClassifier if args.attention else BiGRUClassifier
    model = cls(
        input_dim=input_dim, hidden_dim=args.hidden_dim,
        num_classes=N_CLASSES, dropout=args.dropout,
    ).to(device)

    class_counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float32)
    class_counts[class_counts == 0] = 1.0
    class_weights = len(labels) / (N_CLASSES * class_counts)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    for epoch in range(n_epochs):
        if args.augment > 0:
            train_dataset.train_mode()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == n_epochs - 1:
            print(f"    Epoch {epoch+1:3d}/{n_epochs}: loss={train_loss:.4f}  "
                  f"lr={optimizer.param_groups[0]['lr']:.6f}", flush=True)

    # One evaluation on the test dataset, after training has finished.
    if test_loader is not None:
        preds, true = evaluate(model, test_loader, device)
        scored = classification_metrics(true, preds, N_CLASSES)
        acc = scored["accuracy"]
        f1_m = scored["f1_macro"]
        f1_w = scored["f1_weighted"]

        bundle = metric_bundle(true, preds, n_classes=N_CLASSES, n_boot=2000)
        print(f"\n  Final Test Results:")
        print(f"    Accuracy:     {acc:.4f}")
        print(f"    F1 (macro):   {f1_m:.4f}")
        print(f"    F1 (weight):  {f1_w:.4f}")
        print(f"    Agreement (95% bootstrap CI): "
              f"{format_bundle(bundle, keys=['mcc', 'kappa', 'balanced_accuracy'])}")

        target_names = [TASK_LABEL_MAP[i] for i in range(N_CLASSES)]
        print(classification_report(true, preds, target_names=target_names, digits=4))

        cm = confusion_matrix(true, preds, labels=list(range(N_CLASSES)))
        print("  Confusion Matrix:")
        print(f"  {'':>10s}  " + "  ".join(f"{s:>7s}" for s in TASK_SHORT))
        for i, row in enumerate(cm):
            print(f"  {TASK_SHORT[i]:>10s}  " + "  ".join(f"{v:7d}" for v in row))

        if args.save_model:
            suffix = "_attn" if args.attention else ""
            save_test_results(args.save_model, f"bigru{suffix}_{args.label_scheme}", {
                "model": model_variant, "label_scheme": args.label_scheme,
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
        suffix = "_attn" if args.attention else ""
        save_path = save_dir / f"stage1_bigru_{args.label_scheme}{suffix}_{date_str}.pt"

        save_obj = {
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            "feature_mean": mean,
            "feature_std": std,
            "feature_names": feature_names,
            "task_label_map": task_map,
            "model_variant": model_variant,
            "normalize": args.normalize,
            "label_scheme": args.label_scheme,
            "model_config": {
                "input_dim": input_dim,
                "hidden_dim": args.hidden_dim,
                "num_classes": N_CLASSES,
                "dropout": args.dropout,
                "attention": args.attention,
            },
            "mode": "full",
            "n_epochs": n_epochs,
            "lr_schedule": "constant",
        }
        torch.save(save_obj, save_path)
        print(f"  Saved model to {save_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stage 1: BiGRU Training")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to train_temporal.pkl")
    parser.add_argument("--test-data", type=str, default=None,
                        help="Path to test_temporal.pkl (required for full mode)")
    parser.add_argument("--mode", choices=["cv", "full", "both"], default="cv",
                        help="cv=nested epoch selection, full=fresh fit+one test "
                             "eval, both=selection then the fresh fit")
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
    parser.add_argument("--epochs", type=int, default=50,
                        help="Common maximum epoch. Every inner and development "
                             "run trains for this many epochs.")
    parser.add_argument("--patience", type=int, default=15,
                        help="Unused. Epochs are not chosen by early stopping.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--label-scheme", choices=["fine", "coarse"], default="fine",
                        help="fine=7 tasks, coarse=3 interaction groups")
    parser.add_argument("--normalize", choices=["global", "per-source"], default="global",
                        help="global=pooled-train stats; per-source=each source "
                             "standardized by its own stats (Option A)")
    parser.add_argument("--attention", action="store_true",
                        help="Use attention pooling instead of final hidden")
    parser.add_argument("--augment", type=float, default=0.0, metavar="FRAC",
                        help="Subsequence augmentation min fraction (e.g. 0.7)")
    parser.add_argument("--drop-group", type=str, default=None,
                        help="Ablation: drop one temporal feature group "
                             "(stateless/stateful, see TEMPORAL_FEATURE_GROUPS)")
    parser.add_argument("--keep-only", type=str, default=None,
                        help="Ablation: keep only one temporal feature group")
    parser.add_argument("--shuffle-time", action="store_true",
                        help="H4 ablation: randomly permute timestep order within "
                             "each sequence (destroys temporal order, keeps features)")
    parser.add_argument("--cv-json", type=str, default=None,
                        help="Write machine-readable LOSO CV summary to this path")
    args = parser.parse_args()

    if args.mode in ("full", "both") and args.test_data is None:
        parser.error("--test-data is required for full/both mode")
    if args.mode == "full" and args.cv_checkpoint is None and args.fixed_epochs is None:
        parser.error("--cv-checkpoint or --fixed-epochs required for full mode")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Activate the label scheme: rebind module globals so all helpers below
    # (which read N_CLASSES / TASK_LABEL_MAP / TASK_SHORT) use the active scheme.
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

    model_variant = "BiGRU+Attn" if args.attention else "BiGRU"
    print(f"Device: {device}  |  Model: {model_variant}  |  hidden_dim={args.hidden_dim}"
          f"  |  Label scheme: {args.label_scheme} ({N_CLASSES} classes)")

    print("Loading training data...")
    with open(args.data, "rb") as f:
        data = pickle.load(f)
    sequences = data["sequences"]
    labels = scheme["remap"](data["labels"])
    metadata = data["metadata"]
    feature_names = data["feature_names"]
    task_map = scheme["label_map"]

    datasets = np.array([m["dataset"] for m in metadata])

    # Feature-group ablation: mask per-timestep feature dimensions. Groups are
    # resolved against the canonical TEMPORAL_FEATURE_NAMES order (the pkl stores
    # generic temporal_N labels), with a dimension guard for safety.
    keep_idx = None
    if args.drop_group or args.keep_only:
        canon = C.TEMPORAL_FEATURE_NAMES
        if sequences[0].shape[1] != len(canon):
            raise ValueError(
                f"temporal dim {sequences[0].shape[1]} != {len(canon)} canonical; "
                "cannot map feature groups"
            )
        grp = args.drop_group or args.keep_only
        sel = resolve_group_features(TEMPORAL_FEATURE_GROUPS, grp)
        if args.drop_group:
            keep_idx = select_feature_indices(canon, drop=sel)
            print(f"  Ablation: dropping group '{grp}' ({len(sel)} features)")
        else:
            keep_idx = select_feature_indices(canon, keep=sel)
            print(f"  Ablation: keeping only group '{grp}' ({len(sel)} features)")
        sequences = [s[:, keep_idx] for s in sequences]
        feature_names = [canon[i] for i in keep_idx]

    # H4 ablation: destroy temporal order within each sequence (keep features).
    if args.shuffle_time:
        sequences = [s[np.random.permutation(s.shape[0])] for s in sequences]
        print("  Ablation: timestep order shuffled within each sequence (H4)")

    input_dim = sequences[0].shape[1]
    print(f"  {len(sequences)} sequences, dim={input_dim}")
    print(f"  Sources: {dict(Counter(datasets))}")

    fold_results = None
    selection = None

    if args.mode in ("cv", "both"):
        fold_results, selection = run_nested_cv(
            sequences, labels, datasets, input_dim, feature_names, task_map,
            args, device, pin_memory, num_workers,
        )
        if args.cv_json:
            write_cv_json(
                args.cv_json, fold_results,
                model="bigru_attn" if args.attention else "bigru",
                label_scheme=args.label_scheme, normalize=args.normalize,
                seed=args.seed,
                ablation={
                    "drop_group": args.drop_group, "keep_only": args.keep_only,
                    "shuffle_time": args.shuffle_time,
                },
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
            test_data["labels"] = scheme["remap"](test_data["labels"])
            if keep_idx is not None:
                test_data["sequences"] = [s[:, keep_idx] for s in test_data["sequences"]]
            if args.shuffle_time:
                test_data["sequences"] = [
                    s[np.random.permutation(s.shape[0])] for s in test_data["sequences"]
                ]

        run_full_training(
            sequences, labels, datasets, n_epochs, test_data, input_dim,
            feature_names, task_map, args, device, pin_memory, num_workers,
        )


if __name__ == "__main__":
    main()
