"""Exploratory analysis for the notebook and slides: organic vs recommendation-driven events.

Every function answers one question (stated in its docstring), returns a small pandas table
for display, and saves a slide-ready PNG to figures/ (path in `table.attrs["figure"]`).
Heavy lifting stays in polars so the same calls run on Yambda-50M; pandas only ever holds
the small aggregated result. The module leaves the matplotlib backend alone, so a notebook
keeps its inline backend; only the CLI below switches to Agg. Figures are closed after
saving, so the notebook shows them with `display(Image(table.attrs["figure"]))`.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from src.data.split import is_sorted_by
from src.data.types import LISTEN_PLUS_THRESHOLD, Split

FIG_DIR = Path(__file__).resolve().parents[2] / "figures"
DAY = 86_400
ORGANIC, RECOMMENDED, NEUTRAL = "#2a78d6", "#eb6834", "#8a8984"
INK, INK_2 = "#0b0b0b", "#52514e"
SOURCES = (("organic", True, ORGANIC), ("recommended", False, RECOMMENDED))
EVENT_TYPES = ("listen", "like", "dislike", "unlike", "undislike")
# Yambda paper, Table 2: share of each event type that is recommendation-driven (%).
PAPER_REC_SHARE = {"listen": 48.74, "like": 42.30, "dislike": 48.47, "unlike": 5.01,
                   "undislike": 9.82}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.labelsize": 13, "legend.fontsize": 12, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.8,
    "axes.grid.axis": "y", "axes.axisbelow": True, "lines.linewidth": 2,
})


def _save(fig: plt.Figure, table: pd.DataFrame, name: str,
          fig_dir: Path | None) -> pd.DataFrame:
    out = Path(fig_dir or FIG_DIR)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    table.attrs["figure"] = str(path)
    return table


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of non-negative counts (0 = uniform, 1 = one item takes all)."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return float("nan")
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * total) - (n + 1) / n)


def top_share(counts: np.ndarray, frac: float = 0.01) -> float:
    """Share of all events that go to the most popular `frac` of items."""
    x = np.sort(np.asarray(counts, dtype=np.float64))[::-1]
    k = max(1, int(round(frac * len(x))))
    return float(x[:k].sum() / x.sum())


# (a) -------------------------------------------------------------------------------------

def dataset_summary(events: pl.DataFrame, fig_dir: Path | None = None) -> pd.DataFrame:
    """How big is the data, and what share of each event type is recommendation-driven,
    compared with the Yambda paper's Table 2?"""
    by_type = (events.group_by("event_type")
               .agg(pl.len().alias("events"), pl.col("uid").n_unique().alias("users"),
                    pl.col("item_id").n_unique().alias("items"),
                    (100 * (~pl.col("is_organic")).mean()).alias("recommended_pct"))
               .to_pandas().set_index("event_type").reindex(list(EVENT_TYPES)))
    by_type["events"] = by_type["events"].fillna(0).astype(int)
    by_type["pct_of_events"] = 100 * by_type["events"] / len(events)
    by_type["paper_recommended_pct"] = pd.Series(PAPER_REC_SHARE)
    by_type.loc["all"] = {
        "events": len(events), "users": events["uid"].n_unique(),
        "items": events["item_id"].n_unique(), "pct_of_events": 100.0,
        "recommended_pct": 100 * float((~events["is_organic"]).mean()),
        "paper_recommended_pct": np.nan}
    by_type.attrs["days"] = (events["ts"].max() - events["ts"].min()) / DAY

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(EVENT_TYPES))
    ours = by_type.loc[list(EVENT_TYPES), "recommended_pct"].to_numpy(dtype=float)
    paper = by_type.loc[list(EVENT_TYPES), "paper_recommended_pct"].to_numpy(dtype=float)
    ax.bar(x - 0.2, ours, 0.38, color=RECOMMENDED, label="This data")
    ax.bar(x + 0.2, paper, 0.38, color=NEUTRAL, label="Yambda paper (Table 2)")
    for xi, v in zip(x - 0.2, ours):
        ax.text(xi, (0 if np.isnan(v) else v) + 1, "n/a" if np.isnan(v) else f"{v:.0f}%",
                ha="center", va="bottom", fontsize=11, color=INK_2)
    ax.set_xticks(x, EVENT_TYPES)
    ax.set_ylabel("Recommendation-driven share (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Share of events driven by the recommender, by event type")
    ax.legend(loc="upper right")
    return _save(fig, by_type, "a_dataset_summary", fig_dir)


# (b) -------------------------------------------------------------------------------------

def events_per_day(events: pl.DataFrame, fig_dir: Path | None = None) -> pd.DataFrame:
    """Is traffic stable over time, and does the organic share drift? (A drifting share
    would make the test day unrepresentative of training.)"""
    t0 = int(events["ts"].min())
    daily = (events.with_columns(((pl.col("ts") - t0) // DAY).alias("day"))
             .group_by("day").agg(pl.len().alias("events"),
                                  pl.col("is_organic").sum().alias("organic"))
             .sort("day").to_pandas().set_index("day"))
    daily["recommended"] = daily["events"] - daily["organic"]
    daily["organic_pct"] = 100 * daily["organic"] / daily["events"]

    fig, (top, bot) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    top.bar(daily.index, daily["organic"], 0.85, color=ORGANIC, label="Organic")
    top.bar(daily.index, daily["recommended"], 0.85, bottom=daily["organic"],
            color=RECOMMENDED, label="Recommended")
    top.set_ylabel("Events per day")
    top.set_title("Daily events by source")
    top.set_ylim(0, 1.2 * daily["events"].max())
    top.legend(loc="upper left", ncols=2)
    bot.plot(daily.index, daily["organic_pct"], color=ORGANIC)
    bot.set_ylim(0, 100)
    bot.grid(True, axis="both")
    bot.set_ylabel("Organic (%)")
    bot.set_xlabel("Day since first event")
    return _save(fig, daily, "b_events_per_day", fig_dir)


# (c) -------------------------------------------------------------------------------------

def played_ratio_hist(events: pl.DataFrame, fig_dir: Path | None = None) -> pd.DataFrame:
    """How much of a track do people play, and how many listens clear the 50% Listen+ bar,
    for organic vs recommended listens?"""
    listens = (events.lazy().filter(pl.col("event_type") == "listen")
               .select("is_organic", "played_ratio_pct").collect())
    table = (listens.group_by("is_organic")
             .agg(pl.len().alias("listens"),
                  (100 * (pl.col("played_ratio_pct") >= LISTEN_PLUS_THRESHOLD).mean())
                  .alias("listen_plus_pct"),
                  pl.col("played_ratio_pct").median().alias("median_played_pct"),
                  (100 * (pl.col("played_ratio_pct") > 100).mean()).alias("over_100_pct"))
             .with_columns(pl.when(pl.col("is_organic")).then(pl.lit("organic"))
                           .otherwise(pl.lit("recommended")).alias("source"))
             .drop("is_organic").sort("source").to_pandas().set_index("source"))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.arange(0, 102, 2)
    for label, flag, color in SOURCES:
        vals = (listens.filter(pl.col("is_organic") == flag)["played_ratio_pct"]
                .clip(0, 100).drop_nulls().to_numpy())
        ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=2, color=color,
                label=f"{label.capitalize()} ({table.loc[label, 'listen_plus_pct']:.0f}% Listen+)")
    ax.axvline(LISTEN_PLUS_THRESHOLD, color=INK, linestyle="--", linewidth=1.5)
    ax.text(LISTEN_PLUS_THRESHOLD + 1, ax.get_ylim()[1] * 0.04, "Listen+ threshold (50%)",
            va="bottom", fontsize=11, color=INK)
    ax.set_xlabel("Played ratio (% of track, clipped at 100)")
    ax.set_ylabel("Density")
    ax.set_title("How much of each track gets played")
    ax.legend(loc="upper left")
    return _save(fig, table, "c_played_ratio", fig_dir)


# (d) -------------------------------------------------------------------------------------

def _item_counts(events: pl.DataFrame, organic: bool) -> np.ndarray:
    return (events.lazy()
            .filter((pl.col("event_type") == "listen") & (pl.col("is_organic") == organic))
            .group_by("item_id").len().collect()["len"].sort(descending=True).to_numpy())


def popularity_rank_frequency(events: pl.DataFrame,
                              fig_dir: Path | None = None) -> pd.DataFrame:
    """Do recommended listens pile onto the head of the catalog more than organic ones?
    (Rank-frequency on log-log axes; a steeper head means stronger popularity bias.)"""
    rows = {}
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for label, flag, color in SOURCES:
        c = _item_counts(events, flag)
        rows[label] = {"items_with_listens": len(c), "max_listens": int(c[0]),
                       "median_listens": float(np.median(c)),
                       "items_for_50pct_listens": int(np.searchsorted(
                           np.cumsum(c), 0.5 * c.sum()) + 1)}
        ax.loglog(np.arange(1, len(c) + 1), c, color=color, label=label.capitalize())
    ax.set_xlabel("Item rank (by listens)")
    ax.set_ylabel("Listens")
    ax.set_title("Item popularity: rank vs. listen count")
    ax.legend()
    ax.grid(True, which="major", axis="both")
    return _save(fig, pd.DataFrame(rows).T, "d_popularity_rank_frequency", fig_dir)


# (e) -------------------------------------------------------------------------------------

def concentration(events: pl.DataFrame, fig_dir: Path | None = None) -> pd.DataFrame:
    """How concentrated are listens on few items, organic vs recommended?
    Gini and top-1% share are computed over every item with >= 1 listen from either
    source, so an item only one source reaches counts as a zero for the other."""
    counts = (events.lazy().filter(pl.col("event_type") == "listen")
              .group_by("item_id").agg(pl.col("is_organic").sum().alias("organic"),
                                       (~pl.col("is_organic")).sum().alias("recommended"))
              .collect())
    rows, fig = {}, plt.figure(figsize=(6.2, 5.6))
    ax = fig.gca()
    for label, _, color in SOURCES:
        c = counts[label].to_numpy()
        rows[label] = {"gini": gini(c), "top1pct_item_share": top_share(c, 0.01),
                       "items_reached": int((c > 0).sum())}
        lorenz = np.concatenate([[0], np.cumsum(np.sort(c)) / c.sum()])
        ax.plot(np.linspace(0, 1, len(lorenz)), lorenz, color=color,
                label=f"{label.capitalize()} (Gini {rows[label]['gini']:.2f})")
    ax.grid(True, axis="both")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle="--", linewidth=1.2, label="Equal share")
    ax.set_xlabel("Cumulative share of items (least to most listened)")
    ax.set_ylabel("Cumulative share of listens")
    ax.set_title("Listen concentration (Lorenz curves)")
    ax.legend(loc="upper left")
    return _save(fig, pd.DataFrame(rows).T, "e_concentration", fig_dir)


# (f) -------------------------------------------------------------------------------------

def user_activity(events: pl.DataFrame, fig_dir: Path | None = None) -> pd.DataFrame:
    """How active are users, and do individual users mix organic and recommended listening
    or lean to one side?"""
    per_user = (events.group_by("uid")
                .agg(pl.len().alias("events"),
                     (100 * pl.col("is_organic").mean()).alias("organic_pct"),
                     ((pl.col("ts").max() - pl.col("ts").min()) / DAY).alias("active_span_days")))
    table = (per_user.select("events", "organic_pct", "active_span_days").to_pandas()
             .describe(percentiles=[0.1, 0.5, 0.9]).T)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    ev = per_user["events"].to_numpy()
    wide = ev.max() > 10 * ev.min()   # real data spans decades; synthetic does not
    bins = (np.logspace(np.log10(ev.min()), np.log10(ev.max() + 1), 40) if wide
            else np.linspace(ev.min(), ev.max() + 1, 40))
    left.hist(ev, bins=bins, color=NEUTRAL, edgecolor="white", linewidth=0.8)
    if wide:
        left.set_xscale("log")
    left.set_xlabel("Events per user" + (" (log scale)" if wide else ""))
    left.set_ylabel("Users")
    left.set_title("User activity")
    right.hist(per_user["organic_pct"].to_numpy(), bins=np.arange(0, 102, 4), color=ORGANIC,
               edgecolor="white", linewidth=0.8)
    right.set_xlabel("Organic share of a user's events (%)")
    right.set_ylabel("Users")
    right.set_title("Per-user organic share")
    fig.tight_layout()
    return _save(fig, table, "f_user_activity", fig_dir)


# (g) -------------------------------------------------------------------------------------

def relisten_rate(events: pl.DataFrame, fig_dir: Path | None = None) -> pd.DataFrame:
    """Is organic listening mostly habit (re-listens) and recommended listening mostly
    discovery? A Listen+ event is a re-listen if the user had listened to the same
    track at any earlier time in the log, at any played ratio. The log is left-censored,
    so early re-listens of pre-log favourites count as first listens (a lower bound)."""
    if not is_sorted_by(events, "uid", "ts"):   # row order must be time order per user
        events = events.sort("uid", "ts")
    listens = (events.lazy().filter(pl.col("event_type") == "listen")
               .select("uid", "item_id", "is_organic", "played_ratio_pct")
               .with_columns((~pl.struct("uid", "item_id").is_first_distinct())
                             .alias("is_relisten"))
               .drop("uid", "item_id").collect())
    table = (listens.filter(pl.col("played_ratio_pct") >= LISTEN_PLUS_THRESHOLD)
             .group_by("is_organic")
             .agg(pl.len().alias("listens_plus"),
                  (100 * pl.col("is_relisten").mean()).alias("relisten_pct"))
             .with_columns(pl.when(pl.col("is_organic")).then(pl.lit("organic"))
                           .otherwise(pl.lit("recommended")).alias("source"))
             .drop("is_organic").sort("source").to_pandas().set_index("source"))

    fig, ax = plt.subplots(figsize=(6, 4.6))
    labels = [s[0] for s in SOURCES]
    vals = table.loc[labels, "relisten_pct"].to_numpy()
    ax.bar([lab.capitalize() for lab in labels], vals, 0.55, color=[s[2] for s in SOURCES])
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", color=INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Listen+ events that are re-listens (%)")
    ax.set_title("Re-listening by source")
    return _save(fig, table, "g_relisten_rate", fig_dir)


# (h) -------------------------------------------------------------------------------------

def eval_window_composition(split: Split, fig_dir: Path | None = None) -> pd.DataFrame:
    """What does the model have to predict on the eval day? Share of Listen+ targets that
    are organic vs recommended and repeat vs novel, and the share of target items never
    seen in training (cold items no ID-based model can rank).

    Works on the val or the test split (attrs["window"] says which). Design choices should
    be read off the val day; the test-day table is only a description of what gets scored.
    """
    t = split.targets.filter(pl.col("target_type") == "listen_plus")
    cross = (t.group_by("is_organic", "is_repeat").len()
             .with_columns((100 * pl.col("len") / t.height).alias("pct")))
    pct = {(o, r): v for o, r, v in cross.select("is_organic", "is_repeat", "pct").iter_rows()}
    cold = t.select("i").unique().join(split.train.select("i").unique(), on="i", how="anti")
    cold_target_rows = t.join(cold, on="i", how="semi").height
    table = pd.DataFrame({
        "repeat_pct": {s: pct.get((f, True), 0.0) for s, f, _ in SOURCES},
        "novel_pct": {s: pct.get((f, False), 0.0) for s, f, _ in SOURCES}})
    table["total_pct"] = table.sum(axis=1)
    table.loc["all"] = table.sum()
    table.attrs.update({
        "window": split.mode, "n_targets": t.height, "n_eval_users": t["u"].n_unique(),
        # within-day replays: > 1 means the official multiplicity metrics differ from ours
        "listen_plus_events_per_target": (float(t["n_events"].sum()) / max(t.height, 1)
                                          if "n_events" in t.columns else float("nan")),
        "cold_item_share_of_target_items": cold.height / max(t["i"].n_unique(), 1),
        "cold_item_share_of_targets": cold_target_rows / max(t.height, 1)})

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(2)
    for k, (label, _, color) in enumerate(SOURCES):
        vals = table.loc[label, ["repeat_pct", "novel_pct"]].to_numpy(dtype=float)
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=color, label=label.capitalize())
        for xi, v in zip(x + (k - 0.5) * 0.38, vals):
            ax.text(xi, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(x, ["Repeat (seen in train)", "Novel for the user"])
    ax.set_ylabel("Share of Listen+ targets (%)")
    ax.set_ylim(0, max(60, float(table.iloc[:2, :2].to_numpy().max()) + 10))
    ax.set_title(f"{split.mode.capitalize()}-window targets "
                 f"(cold items: {100 * table.attrs['cold_item_share_of_target_items']:.1f}%"
                 " of target items)")
    ax.legend(loc="upper right")
    return _save(fig, table, f"h_{split.mode}_window_composition", fig_dir)


def run_all(events: pl.DataFrame, split: Split, fig_dir: Path | None = None,
            val_split: Split | None = None) -> dict[str, pd.DataFrame]:
    """Every EDA table in slide order, figures written to fig_dir.

    `split` is the test split; the window composition is computed on the val day too
    (built here if not passed), since that is the day design choices may look at.
    """
    if val_split is None:
        from src.data.split import global_temporal_split
        val_split = global_temporal_split(events, mode="val")
    return {
        "a_dataset_summary": dataset_summary(events, fig_dir),
        "b_events_per_day": events_per_day(events, fig_dir),
        "c_played_ratio": played_ratio_hist(events, fig_dir),
        "d_popularity": popularity_rank_frequency(events, fig_dir),
        "e_concentration": concentration(events, fig_dir),
        "f_user_activity": user_activity(events, fig_dir),
        "g_relisten": relisten_rate(events, fig_dir),
        "h_window_val": eval_window_composition(val_split, fig_dir),
        "h_window_test": eval_window_composition(split, fig_dir),
    }


if __name__ == "__main__":
    import argparse

    import matplotlib

    matplotlib.use("Agg")  # headless CLI only; importing the module must not switch backends
    from src.data.load import load_embeddings, load_events
    from src.data.split import global_temporal_split

    ap = argparse.ArgumentParser(description="Run all EDA and print tables.")
    ap.add_argument("--root", default="data/synth")
    ap.add_argument("--span", type=float, nargs=2, default=(200, 400))
    ap.add_argument("--figs", default=None)
    a = ap.parse_args()
    ev = load_events(a.root, tuple(a.span))
    ids, _, _ = load_embeddings(a.root)
    sp = global_temporal_split(ev, ids)
    vsp = global_temporal_split(ev, ids, mode="val")
    pd.set_option("display.width", 160, "display.max_columns", 20, "display.precision", 3)
    for name, tab in run_all(ev, sp, Path(a.figs) if a.figs else None, vsp).items():
        extra = {k: v for k, v in tab.attrs.items() if k != "figure"}
        print(f"\n== {name} ==\n{tab if len(tab) <= 12 else tab.describe().T}\n{extra or ''}")
