"""Retention: aggregate survival curves (activated vs not) and a cohort heatmap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .plotting import ACCENT, MUTED, NAVY, SLATE, savefig


def retention_curve(users: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    """Week-age retention for activated vs non-activated.

    Censoring-safe: at each week_age we divide active users by the users who were
    *observable* at that age (the activity table already excludes censored weeks).
    """
    merged = activity.merge(users[["user_id", "activated"]], on="user_id")
    g = (
        merged.groupby(["activated", "week_age"])
        .active.mean()
        .reset_index(name="retention")
    )
    return g


def plot_retention_curve(g: pd.DataFrame, path: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.4))
    styles = {True: ("Activated", NAVY), False: ("Not activated", ACCENT)}
    for flag, (label, color) in styles.items():
        s = g[g.activated == flag].sort_values("week_age")
        ax.plot(s.week_age, s.retention, marker="o", color=color, lw=2, label=label)
    ax.set_xlabel("Weeks since signup")
    ax.set_ylabel("Retention")
    ax.set_ylim(0, 1.02)
    ax.set_title("Retention curves: activation flattens the curve")
    ax.legend(loc="upper right")
    savefig(fig, path)


def cohort_matrix(users: pd.DataFrame, activity: pd.DataFrame,
                  max_cohort: int = 14) -> pd.DataFrame:
    """Signup-week cohorts x week-age retention (%). Only mature-enough cells shown."""
    merged = activity.merge(users[["user_id", "signup_week"]], on="user_id")
    merged = merged[merged.signup_week <= max_cohort]
    mat = (
        merged.groupby(["signup_week", "week_age"]).active.mean().unstack("week_age")
    )
    return mat


def plot_cohort_heatmap(mat: pd.DataFrame, path: str,
                        spike=(9, 11)) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("nv", ["#f4f7fb", NAVY])
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    data = mat.values
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)

    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([f"Wk {i}" for i in mat.index])
    ax.set_xlabel("Weeks since signup")
    ax.set_ylabel("Signup cohort")
    ax.set_title("Cohort retention — the weeks 9\u201311 cohort underperforms")
    ax.grid(False)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                        fontsize=7.5, color="white" if v > 0.5 else SLATE)
    # outline the bad cohort band
    lo, hi = spike
    ax.add_patch(plt.Rectangle((-.5, lo - .5), mat.shape[1], hi - lo + 1,
                 fill=False, edgecolor=ACCENT, lw=2))
    fig.colorbar(im, ax=ax, label="Retention", fraction=0.025, pad=0.02)
    savefig(fig, path)
