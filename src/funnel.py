"""Acquisition funnel: stage counts, step conversion, and the biggest leak."""

from __future__ import annotations

import pandas as pd

from .plotting import ACCENT, INK, MUTED, NAVY, savefig

STAGES = ["Signed up", "Completed onboarding", "Activated", "Subscribed"]


def funnel_table(users: pd.DataFrame) -> pd.DataFrame:
    n = len(users)
    counts = [
        n,
        int(users.onboarding_completed.sum()),
        int(users.activated.sum()),
        int(users.subscribed.sum()),
    ]
    df = pd.DataFrame({"stage": STAGES, "users": counts})
    df["pct_of_top"] = df.users / n
    # step conversion = users at this stage / users at previous stage
    df["step_conversion"] = df.users / df.users.shift(1)
    df.loc[0, "step_conversion"] = 1.0
    df["step_dropoff"] = 1 - df.step_conversion
    return df


def plot_funnel(df: pd.DataFrame, path: str) -> int:
    """Render the funnel; highlight the worst step in the accent colour.
    Returns the index of the worst (highest-dropoff) step."""
    import matplotlib.pyplot as plt

    worst = int(df["step_dropoff"].iloc[1:].idxmax())
    colors = [ACCENT if i == worst else NAVY for i in range(len(df))]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.barh(df.stage[::-1], df.users[::-1], color=colors[::-1], height=0.62)
    ax.set_xlabel("Users")
    ax.set_title("Acquisition funnel — the leak is at activation, not signup")
    ax.invert_yaxis()
    ax.grid(False)

    # annotate counts + step conversion
    for bar, (_, row) in zip(bars, df[::-1].iterrows()):
        ax.text(
            bar.get_width() + len(df) * 6,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row.users):,}  ({row.pct_of_top:.0%})",
            va="center", fontsize=10, color=INK,
        )
    # dropoff callouts between bars
    for i in range(1, len(df)):
        y = len(df) - 1 - i + 0.5
        ax.text(
            df.users.max() * 0.62, y,
            f"\u2193 {df.step_dropoff.iloc[i]:.0%} drop",
            va="center", fontsize=9,
            color=ACCENT if i == worst else MUTED, fontweight="bold",
        )
    ax.margins(x=0.18)
    savefig(fig, path)
    return worst
