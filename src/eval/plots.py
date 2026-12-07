"""Presentation figures for model comparisons. matplotlib only; every function returns the Axes.

Error bars are 95% user-level bootstrap CIs (metrics.bootstrap_ci), the same numbers the
results tables print, so a figure and its table never disagree.
"""
from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from src.eval.metrics import EvalResult, bootstrap_ci

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # fixed categorical order, never cycled
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax: Axes, ylabel: str) -> Axes:
    """Recessive axes: no top/right spines, light horizontal grid behind the marks."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=INK)
    return ax


def _ci_arrays(results: Sequence[EvalResult], metric: str, n: int, seed: int):
    """Means and asymmetric error-bar half-widths for a list of runs."""
    cis = [bootstrap_ci(r.per_user[metric], n=n, seed=seed) for r in results]
    means = np.array([c.mean for c in cis])
    err = np.array([[c.mean - c.lo for c in cis], [c.hi - c.mean for c in cis]])
    return means, err


def plot_model_comparison(results: Sequence[EvalResult], metric: str = "ndcg@10",
                          ax: Axes | None = None, n: int = 1000, seed: int = 0) -> Axes:
    """One bar per run with its 95% CI, value printed above the error bar."""
    ax = ax or plt.subplots(figsize=(max(4, 1.1 * len(results)), 3.6))[1]
    means, err = _ci_arrays(results, metric, n, seed)
    x = np.arange(len(results))
    ax.bar(x, means, width=0.55, color=SERIES[0], yerr=err, capsize=3,
           error_kw={"ecolor": INK_2, "elinewidth": 1})
    for xi, m, hi in zip(x, means, err[1]):
        ax.annotate(f"{m:.4f}", (xi, m + hi), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [r.label for r in results], rotation=20, ha="right")
    ax.set_title(f"{metric} by model (95% bootstrap CI)", color=INK, fontsize=11, loc="left")
    return _style(ax, metric)


def plot_subset_bars(results_by_subset: dict[str, Sequence[EvalResult]], metric: str = "ndcg@10",
                     subsets: Sequence[str] = ("organic", "recommended"),
                     ax: Axes | None = None, n: int = 1000, seed: int = 0) -> Axes:
    """Grouped bars: per model, its score on each test subset (e.g. organic vs recommended)."""
    labels = [r.label for r in results_by_subset[subsets[0]]]
    ax = ax or plt.subplots(figsize=(max(5, 1.4 * len(labels)), 3.8))[1]
    width = 0.8 / len(subsets)
    x = np.arange(len(labels))
    for j, sub in enumerate(subsets):
        runs = {r.label: r for r in results_by_subset[sub]}
        means, err = _ci_arrays([runs[lab] for lab in labels], metric, n, seed)
        ax.bar(x + (j - (len(subsets) - 1) / 2) * width, means, width=width * 0.92,
               color=SERIES[j], label=sub, yerr=err, capsize=2,
               error_kw={"ecolor": INK_2, "elinewidth": 1})
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.legend(frameon=False, fontsize=9, title="test subset", title_fontsize=9)
    ax.set_title(f"{metric} on test subsets (95% bootstrap CI)", color=INK, fontsize=11, loc="left")
    return _style(ax, metric)


def plot_popularity_bias(results: Sequence[EvalResult], k: int = 10, ax: Axes | None = None,
                         n: int = 1000, seed: int = 0) -> Axes:
    """Accuracy vs mean log-popularity of recs: up-and-left is accurate without leaning on hits.

    Needs results evaluated with item_pop (they carry logpop@k).
    """
    ax = ax or plt.subplots(figsize=(5.5, 4))[1]
    x, xerr = _ci_arrays(results, f"logpop@{k}", n, seed)
    y, yerr = _ci_arrays(results, f"ndcg@{k}", n, seed)
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor="#b5b4ae", elinewidth=1, zorder=1)
    ax.margins(x=0.15, y=0.1)  # room for the point labels
    ax.scatter(x, y, s=64, color=SERIES[0], edgecolor="white", linewidth=2, zorder=2)
    for xi, yi, r in zip(x, y, results):
        ax.annotate(r.label, (xi, yi), xytext=(6, 4), textcoords="offset points",
                    fontsize=8, color=INK)
    ax.set_xlabel(f"mean log(1 + train count) of top-{k} recs", color=INK)
    ax.set_title(f"Popularity bias vs NDCG@{k}", color=INK, fontsize=11, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return _style(ax, f"ndcg@{k}")
