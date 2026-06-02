"""Activation analysis: find the 'magic number' and quantify its impact."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .plotting import ACCENT, GRID, MUTED, NAVY, SLATE, savefig

THRESHOLD = 3


def magic_number_table(users: pd.DataFrame, activity: pd.DataFrame,
                       week: int = 8) -> pd.DataFrame:
    """Retention@`week` and free->paid conversion, bucketed by week-1 core actions."""
    ret = (
        activity[activity.week_age == week]
        .groupby("user_id").active.max()
        .rename("retained")
    )
    df = users.merge(ret, on="user_id", how="inner")  # only users observable at `week`
    df["bucket"] = np.minimum(df.week1_core_actions, 5)
    g = df.groupby("bucket").agg(
        users=("user_id", "size"),
        retention=("retained", "mean"),
        conversion=("subscribed", "mean"),
    ).reset_index()
    g["bucket_label"] = g.bucket.map(lambda b: "5+" if b == 5 else str(int(b)))
    return g


def plot_magic_number(g: pd.DataFrame, week: int, path: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(g))
    colors = [MUTED if b < THRESHOLD else NAVY for b in g.bucket]

    ax1.bar(x, g.retention, color=colors, width=0.62, zorder=3)
    ax1.set_ylabel(f"Week-{week} retention", color=NAVY)
    ax1.set_xlabel("Core actions completed in week 1")
    ax1.set_xticks(x)
    ax1.set_xticklabels(g.bucket_label)
    ax1.set_ylim(0, max(g.retention.max(), g.conversion.max()) * 1.25)
    ax1.set_title("The aha moment: 3 core actions in week 1 is the inflection")

    # conversion as a line on a twin axis
    ax2 = ax1.twinx()
    ax2.plot(x, g.conversion, color=ACCENT, marker="o", lw=2, zorder=4)
    ax2.set_ylabel("Free \u2192 paid conversion", color=ACCENT)
    ax2.set_ylim(0, g.conversion.max() * 1.45)
    ax2.grid(False)

    # threshold marker
    ax1.axvline(THRESHOLD - 0.5, color=ACCENT, ls="--", lw=1.2, alpha=0.7)
    ax1.text(THRESHOLD - 0.45, ax1.get_ylim()[1] * 0.94, " activation threshold",
             color=ACCENT, fontsize=9, va="top")
    savefig(fig, path)


def activation_impact(users: pd.DataFrame, activity: pd.DataFrame,
                      week: int = 8) -> dict:
    """Compare activated vs non-activated on retention and conversion."""
    ret = activity[activity.week_age == week].groupby("user_id").active.max()
    df = users.merge(ret.rename("retained"), on="user_id", how="inner")
    out = {}
    for label, mask in [("activated", df.activated), ("non_activated", ~df.activated)]:
        sub = df[mask]
        out[label] = {
            "share": mask.mean(),
            "retention": sub.retained.mean(),
            "conversion": sub.subscribed.mean(),
        }
    out["retention_multiple"] = (
        out["activated"]["retention"] / out["non_activated"]["retention"]
    )
    out["conversion_multiple"] = (
        out["activated"]["conversion"] / out["non_activated"]["conversion"]
    )
    return out
