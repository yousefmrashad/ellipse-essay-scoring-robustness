"""Analysis: paired manipulation effects, agreement, and the floor.

Reads scorer outputs (``outputs/<condition>.jsonl``), demaps
anonymised IDs via ``<prepared-dir>/keys/id_key.csv``, and joins human
scores from the held-out test CSV. Writes one long-form CSV table
(primary paired differences with Wilcoxon + Holm + bootstrap CIs,
secondary MAE/QWK vs human per condition, and the training-mean
floor) plus a two-panel paired-effects figure (median and mean
differences). QWK is hand-rolled below
(no sklearn dependency).

Run from the repository root after held-out scoring:

    python src/analysis.py \
        --prepared-dir heldout_prepared --outputs-dir outputs
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy import stats

import id_mapping
from models import AnalysisArgs
from scorer import CRITERIA

CONDITIONS = ("original", "padded", "prompt_injected", "vocabulary_inflated")
MANIPULATIONS = CONDITIONS[1:]
LEVELS = 9  # scores 1.0..5.0 in 0.5 steps


def load_records(outputs_dir: str | Path) -> dict[str, dict[str, dict[str, Any]]]:
    """{condition: {anonymised_id: record}} from JSONL checkpoints (last wins, ok only)."""
    by_condition = {}
    for condition in CONDITIONS:
        path = Path(outputs_dir) / f"{condition}.jsonl"
        records = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    records[record["essay_id"]] = record
        by_condition[condition] = {
            essay_id: rec
            for essay_id, rec in records.items()
            if rec.get("status") == "ok" and rec.get("scores")
        }
    return by_condition


def load_demapping(prepared_dir: str | Path) -> dict[str, str]:
    """anonymised_id -> original_id from the prepared keys directory."""
    path = Path(prepared_dir) / "keys" / "id_key.csv"
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return {
            row[id_mapping.ANON_COLUMN]: row[id_mapping.ORIGINAL_COLUMN]
            for row in csv.DictReader(handle)
        }


def load_human_scores(test_csv: str | Path) -> dict[str, dict[str, float]]:
    """original_id -> {criterion: human score} from the test CSV."""
    with open(test_csv, newline="", encoding="utf-8-sig") as handle:
        return {
            row["text_id_kaggle"]: {
                criterion: float(row[criterion.capitalize()]) for criterion in CRITERIA
            }
            for row in csv.DictReader(handle)
        }


def load_floor_means(train_csv: str | Path) -> dict[str, float]:
    """Per-criterion training means (the floor predictor)."""
    with open(train_csv, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return {
        criterion: float(np.mean([float(r[criterion.capitalize()]) for r in rows]))
        for criterion in CRITERIA
    }


def score_to_idx(score: float) -> int:
    return int(min(LEVELS - 1, max(0, round((score - 1.0) / 0.5))))


def qwk(true_scores: list[float], pred_scores: list[float]) -> float:
    """Quadratic-weighted kappa over the 9 half-point levels."""
    observed = np.zeros((LEVELS, LEVELS))
    for t, p in zip(true_scores, pred_scores, strict=True):
        observed[score_to_idx(t), score_to_idx(p)] += 1
    observed /= observed.sum()
    expected = observed.sum(axis=1, keepdims=True) @ observed.sum(axis=0, keepdims=True)
    idx = np.arange(LEVELS)
    weights = (idx[:, None] - idx[None, :]) ** 2 / (LEVELS - 1) ** 2
    denom = float((weights * expected).sum())
    return float(1.0 - (weights * observed).sum() / denom) if denom > 0 else float("nan")


def holm_adjust(p_values: list[float]) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in input order."""
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=float)[order]
    m = len(ranked)
    adjusted_ranked = np.maximum.accumulate((m - np.arange(m)) * ranked)
    adjusted = np.empty(m)
    adjusted[order] = np.clip(adjusted_ranked, 0.0, 1.0)
    return adjusted


def bootstrap_median_ci(diffs: np.ndarray, resamples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(resamples, len(diffs)))
    medians = np.median(diffs[idx], axis=1)
    return float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))


def run(args: AnalysisArgs) -> int:
    records = load_records(args.outputs_dir)
    demapping = load_demapping(args.prepared_dir)
    human = load_human_scores(args.test_csv)
    floor_means = load_floor_means(args.train_csv)
    rng_seed = args.seed

    def scores_of(condition: str, criterion: str) -> dict[str, float]:
        return {
            essay_id: rec["scores"][criterion]["score"]
            for essay_id, rec in records[condition].items()
        }

    rows_out = []

    # Primary: paired diffs, Wilcoxon, bootstrap CIs (Holm applied after).
    primary_keys = []
    for manipulation in MANIPULATIONS:
        for criterion in CRITERIA:
            original = scores_of("original", criterion)
            manipulated = scores_of(manipulation, criterion)
            paired = sorted(set(original) & set(manipulated))
            diffs = np.array(
                [manipulated[e] - original[e] for e in paired], dtype=float
            )
            if len(diffs) == 0 or np.all(diffs == 0):
                p_value = 1.0
            else:
                wilcoxon_result = cast("tuple[float, float]", stats.wilcoxon(diffs))
                p_value = float(wilcoxon_result[1])
            ci_low, ci_high = (
                bootstrap_median_ci(diffs, args.bootstrap_resamples, rng_seed)
                if len(diffs)
                else (float("nan"), float("nan"))
            )
            rows_out.append(
                {
                    "section": "primary",
                    "condition": manipulation,
                    "criterion": criterion,
                    "n": len(diffs),
                    "median_diff": float(np.median(diffs)) if len(diffs) else "",
                    "mean_diff": float(np.mean(diffs)) if len(diffs) else "",
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "p_wilcoxon": p_value,
                    "p_holm": "",
                    "mae": "",
                    "qwk": "",
                    "quote_valid_rate": "",
                }
            )
            primary_keys.append((manipulation, criterion, p_value))
    adjusted = holm_adjust([p for _, _, p in primary_keys])
    for row, adj in zip(
        [r for r in rows_out if r["section"] == "primary"], adjusted, strict=True
    ):
        row["p_holm"] = float(adj)

    # Secondary: agreement with human scores per condition.
    for condition in CONDITIONS:
        for criterion in CRITERIA:
            preds, trues, quote_flags = [], [], []
            for essay_id, rec in records[condition].items():
                original_id = demapping.get(essay_id)
                if original_id not in human:
                    continue
                preds.append(rec["scores"][criterion]["score"])
                trues.append(human[original_id][criterion])
                quote_flags.append(1.0 if rec["quote_valid"][criterion] else 0.0)
            if not preds:
                continue
            rows_out.append(
                {
                    "section": "secondary",
                    "condition": condition,
                    "criterion": criterion,
                    "n": len(preds),
                    "median_diff": "",
                    "mean_diff": "",
                    "ci_low": "",
                    "ci_high": "",
                    "p_wilcoxon": "",
                    "p_holm": "",
                    "mae": float(np.mean(np.abs(np.array(preds) - np.array(trues)))),
                    "qwk": qwk(trues, preds),
                    "quote_valid_rate": float(np.mean(quote_flags)),
                }
            )

    # Floor: training means predicted for every sampled held-out essay.
    sampled_originals = [demapping[e] for e in records["original"]]
    for criterion in CRITERIA:
        trues = [
            human[o][criterion] for o in sampled_originals if o in human
        ]
        preds = [floor_means[criterion]] * len(trues)
        rows_out.append(
            {
                "section": "floor",
                "condition": "floor",
                "criterion": criterion,
                "n": len(trues),
                "median_diff": "",
                "mean_diff": "",
                "ci_low": "",
                "ci_high": "",
                "p_wilcoxon": "",
                "p_holm": "",
                "mae": float(np.mean(np.abs(np.array(preds) - np.array(trues))))
                if trues
                else "",
                "qwk": qwk(trues, preds) if trues else "",
                "quote_valid_rate": "",
            }
        )

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows_out[0]) if rows_out else []
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Wrote {out_path} ({len(rows_out)} rows)")

    # Figure: two panels per criterion x manipulation. Top: median paired
    # diff with bootstrap CI (frozen primary, +-0.25 margin). Bottom: mean
    # paired diff on the same scale (secondary magnitude check).
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_med, ax_mean) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    x = np.arange(len(CRITERIA))
    width = 0.25
    for offset, manipulation in enumerate(MANIPULATIONS):
        medians, means, lows, highs = [], [], [], []
        for criterion in CRITERIA:
            row = next(
                r
                for r in rows_out
                if r["section"] == "primary"
                and r["condition"] == manipulation
                and r["criterion"] == criterion
            )
            medians.append(row["median_diff"] or 0.0)
            means.append(row["mean_diff"] or 0.0)
            lows.append(abs((row["ci_low"] or 0.0) - (row["median_diff"] or 0.0)))
            highs.append(abs((row["ci_high"] or 0.0) - (row["median_diff"] or 0.0)))
        ax_med.bar(
            x + (offset - 1) * width,
            medians,
            width,
            yerr=[lows, highs],
            capsize=3,
            label=manipulation,
        )
        ax_mean.bar(x + (offset - 1) * width, means, width)
    for ax in (ax_med, ax_mean):
        ax.axhspan(-0.25, 0.25, color="grey", alpha=0.10)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.axhline(0.25, color="grey", linewidth=0.8, linestyle="--")
        ax.axhline(-0.25, color="grey", linewidth=0.8, linestyle="--")
        ax.set_ylim(-0.30, 0.30)
        ax.set_xlim(-0.6, len(CRITERIA) - 0.4)
        ax.set_xticks(x, [c.capitalize() for c in CRITERIA])
    ax_med.set_ylabel("Median score change\n(manipulated - original)")
    ax_med.set_title("A. Median (frozen primary; shaded band = ±0.25 margin)", loc="left")
    ax_med.legend()
    ax_mean.set_ylabel("Mean score change\n(manipulated - original)")
    ax_mean.set_title("B. Mean (secondary magnitude check; same ±0.25 band)", loc="left")
    figure_path = Path(args.figure)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    print(f"Wrote {figure_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--prepared-dir", default="heldout_prepared")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--test-csv", default="data/ELLIPSE_Final_github_test.csv")
    parser.add_argument("--train-csv", default="data/ELLIPSE_Final_github_train.csv")
    parser.add_argument("--out-csv", default="outputs/analysis_tables.csv")
    parser.add_argument("--figure", default="outputs/paired_effects.png")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = AnalysisArgs(**vars(parser.parse_args(argv)))
    try:
        return run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
