"""Epoch selection for nested leave-one-dataset-out.

The training scripts call these helpers. The tests lock the decision itself:
average the scores at each epoch, break ties toward the earlier epoch, and
keep the outer dataset out of that choice.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.training import (
    load_cv_checkpoint,
    nested_lodo_schedule,
    resolve_n_epochs,
    run_nested_lodo,
    save_cv_checkpoint,
    select_epoch,
)


SOURCES = ["basketball", "pokemon", "weather"]

# Directed one-dataset curves. Peaks disagree so the mean, not the average
# of the peak epochs, has to be what we select.
INNER = {
    ("basketball", "pokemon"): [0.2, 0.9, 0.2, 0.2, 0.2],
    ("pokemon", "basketball"): [0.2, 0.2, 0.2, 0.2, 0.9],
    ("pokemon", "weather"): [0.1, 0.1, 0.8, 0.1, 0.1],
    ("weather", "pokemon"): [0.1, 0.1, 0.4, 0.1, 0.1],
    ("basketball", "weather"): [0.1, 0.1, 0.1, 0.7, 0.3],
    ("weather", "basketball"): [0.1, 0.1, 0.1, 0.3, 0.7],
}

# Two-dataset curves, keyed by the held-out dataset. Each one peaks at a
# different epoch from the inner choice for that outer dataset.
DEV = {
    "weather": [0.0, 0.2, 0.95, 0.2, 0.1],
    "basketball": [0.0, 0.0, 0.3, 0.0, 0.99],
    "pokemon": [0.05, 0.05, 0.05, 0.4, 0.99],
}


class _Args:
    def __init__(self):
        self.fixed_epochs = None
        self.fixed_iterations = None
        self.cv_checkpoint = None


def _fit_run(calls):
    def fit_run(train_sources, val_source, capture_epoch):
        calls.append((tuple(train_sources), val_source, capture_epoch))
        if val_source in train_sources:
            raise AssertionError("validation dataset leaked into training")
        if capture_epoch is None:
            curve = INNER[(train_sources[0], val_source)]
            return {"curve": list(curve), "n_train": 10, "n_val": 5}
        curve = DEV[val_source]
        f1 = curve[capture_epoch - 1]
        return {
            "curve": list(curve),
            "n_train": 20,
            "n_val": 5,
            "y_true": np.array([0, 1]),
            "y_pred": np.array([0, 1]),
            "metrics": {
                "accuracy": f1,
                "f1_macro": f1,
                "f1_weighted": f1,
                "mcc": 0.0,
                "kappa": 0.0,
                "confusion_matrix": [[1, 0], [0, 1]],
            },
        }
    return fit_run


class ScheduleTests(unittest.TestCase):
    def test_matches_the_three_dataset_protocol(self):
        plan = {p["outer"]: p for p in nested_lodo_schedule(SOURCES)}

        self.assertEqual(
            plan["weather"]["inner_runs"],
            [("basketball", "pokemon"), ("pokemon", "basketball")],
        )
        self.assertEqual(plan["weather"]["refit_sources"], ["basketball", "pokemon"])

        self.assertEqual(
            set(plan["basketball"]["inner_runs"]),
            {("weather", "pokemon"), ("pokemon", "weather")},
        )
        self.assertEqual(set(plan["basketball"]["refit_sources"]), {"pokemon", "weather"})

        self.assertEqual(
            plan["pokemon"]["inner_runs"],
            [("basketball", "weather"), ("weather", "basketball")],
        )
        self.assertEqual(plan["pokemon"]["refit_sources"], ["basketball", "weather"])

    def test_requires_exactly_three_unique_datasets(self):
        with self.assertRaises(ValueError):
            nested_lodo_schedule(["basketball", "pokemon"])
        with self.assertRaises(ValueError):
            nested_lodo_schedule(SOURCES + ["recipes"])
        with self.assertRaises(ValueError):
            nested_lodo_schedule(["basketball", "pokemon", "pokemon"])


class SelectEpochTests(unittest.TestCase):
    def test_averages_scores_not_peak_epochs(self):
        # One curve peaks at epoch 10, the other at epoch 40. Epoch 25, the
        # average of those peaks, is a valley. The tied peaks resolve to 10.
        left = [0.1] * 50
        right = [0.1] * 50
        left[9] = 0.9
        right[39] = 0.9
        epoch, mean = select_epoch([left, right])
        self.assertEqual(epoch, 10)
        self.assertAlmostEqual(mean[24], 0.1)
        self.assertGreater(mean[9], mean[24])

    def test_compromise_epoch_wins_when_it_scores_better(self):
        left = [0.1] * 50
        right = [0.1] * 50
        left[9] = 0.80
        right[39] = 0.80
        for i in range(20, 30):
            left[i] = 0.60
            right[i] = 0.60
        # The plateau is epochs 21-30. The earliest of them wins the tie.
        self.assertEqual(select_epoch([left, right])[0], 21)

    def test_tie_breaks_to_the_earlier_epoch(self):
        epoch, _ = select_epoch([[0.2, 0.5, 0.5], [0.2, 0.5, 0.5]])
        self.assertEqual(epoch, 2)

    def test_curve_order_does_not_change_the_epoch(self):
        left = [0.1, 0.8, 0.3]
        right = [0.4, 0.2, 0.9]
        self.assertEqual(select_epoch([left, right])[0], select_epoch([right, left])[0])
        # Peaks are epochs 2 and 3. The mean peaks at 3, not at their average.
        self.assertEqual(select_epoch([left, right])[0], 3)

    def test_curves_must_share_a_length(self):
        with self.assertRaises(ValueError):
            select_epoch([[0.1, 0.2], [0.1, 0.2, 0.3]])


class NestedProtocolTests(unittest.TestCase):
    def test_outer_checkpoint_ignores_its_own_curve(self):
        calls = []
        result = run_nested_lodo(SOURCES, _fit_run(calls))
        by_outer = {r["held_out_source"]: r for r in result["fold_results"]}

        self.assertEqual(by_outer["weather"]["selected_epoch"], 2)
        self.assertEqual(by_outer["basketball"]["selected_epoch"], 3)
        self.assertEqual(by_outer["pokemon"]["selected_epoch"], 4)
        # The weather development curve peaks at epoch 3. The reported score
        # is the inner-chosen checkpoint, epoch 2.
        self.assertAlmostEqual(by_outer["weather"]["f1_macro"], DEV["weather"][1])
        self.assertNotAlmostEqual(by_outer["weather"]["f1_macro"], max(DEV["weather"]))

        self.assertEqual(result["selection"]["final_epoch"], 5)
        self.assertEqual(
            result["selection"]["outer_epochs"],
            {"basketball": 3, "pokemon": 4, "weather": 2},
        )
        self.assertEqual(
            calls,
            [
                (("pokemon",), "weather", None),
                (("weather",), "pokemon", None),
                (("pokemon", "weather"), "basketball", 3),
                (("basketball",), "weather", None),
                (("weather",), "basketball", None),
                (("basketball", "weather"), "pokemon", 4),
                (("basketball",), "pokemon", None),
                (("pokemon",), "basketball", None),
                (("basketball", "pokemon"), "weather", 2),
            ],
        )

    def test_refit_metrics_must_be_the_captured_epoch(self):
        def fit_run(train_sources, val_source, capture_epoch):
            if capture_epoch is None:
                return {"curve": [0.1, 0.2, 0.3], "n_train": 1, "n_val": 1}
            return {
                "curve": [0.4, 0.9, 0.1],
                "n_train": 1,
                "n_val": 1,
                "y_true": np.array([0]),
                "y_pred": np.array([0]),
                "metrics": {"f1_macro": 0.9, "accuracy": 0.9},
            }

        with self.assertRaises(RuntimeError):
            run_nested_lodo(SOURCES, fit_run)


class NamedMetricTests(unittest.TestCase):
    """Stage 2 selects on `ts_f1_macro` and has no `f1_macro` key."""

    @staticmethod
    def _stage2_fit_run(score_key, report=None):
        inner = _fit_run([])

        def fit_run(train_sources, val_source, capture_epoch):
            out = inner(train_sources, val_source, capture_epoch)
            if capture_epoch is not None:
                f1 = out["metrics"].pop("f1_macro")
                out["metrics"] = {score_key: f1 if report is None else report,
                                  "ts_accuracy": f1, "segment_f1": 0.1}
            return out
        return fit_run

    def test_selects_on_the_named_metric(self):
        result = run_nested_lodo(SOURCES, self._stage2_fit_run("ts_f1_macro"),
                                 metric="ts_f1_macro")
        by_outer = {r["held_out_source"]: r for r in result["fold_results"]}
        self.assertEqual(by_outer["weather"]["selected_epoch"], 2)
        self.assertAlmostEqual(by_outer["weather"]["ts_f1_macro"], DEV["weather"][1])
        self.assertEqual(result["selection"]["final_epoch"], 5)
        self.assertEqual(result["selection"]["metric"], "ts_f1_macro")

    def test_missing_metric_is_an_error(self):
        with self.assertRaises(KeyError):
            run_nested_lodo(SOURCES, self._stage2_fit_run("ts_f1_macro"))

    def test_named_metric_must_match_the_curve(self):
        with self.assertRaises(RuntimeError):
            run_nested_lodo(SOURCES, self._stage2_fit_run("ts_f1_macro", report=0.123),
                            metric="ts_f1_macro")


class ResolveBudgetTests(unittest.TestCase):
    def test_final_epoch_beats_a_legacy_median(self):
        args = _Args()
        self.assertEqual(resolve_n_epochs(args, selection={"final_epoch": 24}), 24)
        args.fixed_epochs = 7
        self.assertEqual(resolve_n_epochs(args, selection={"final_epoch": 24}), 7)

    def test_checkpoint_roundtrip_prefers_final_epoch(self):
        folds = [{
            "held_out_source": "weather",
            "selected_epoch": 2,
            "f1_macro": 0.2,
            "n_train": 1,
            "n_val": 1,
        }]
        selection = {"final_epoch": 5, "outer_epochs": {"weather": 2}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cv.pkl"
            save_cv_checkpoint(path, folds, {"hidden_dim": 64}, selection=selection)
            ckpt = load_cv_checkpoint(path)
            self.assertEqual(ckpt["mode"], "nested_lodo")
            self.assertEqual(ckpt["final_epoch"], 5)
            self.assertNotIn("median_epoch", ckpt)

            args = _Args()
            args.cv_checkpoint = str(path)
            self.assertEqual(resolve_n_epochs(args), 5)

    def test_legacy_checkpoint_still_uses_the_median(self):
        folds = [{"best_epoch": 10}, {"best_epoch": 30}, {"best_epoch": 20}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cv.pkl"
            save_cv_checkpoint(path, folds, {})
            ckpt = load_cv_checkpoint(path)
            self.assertEqual(ckpt["mode"], "loso_cv")
            self.assertEqual(ckpt["median_epoch"], 20)
            args = _Args()
            args.cv_checkpoint = str(path)
            self.assertEqual(resolve_n_epochs(args), 20)


if __name__ == "__main__":
    unittest.main()
