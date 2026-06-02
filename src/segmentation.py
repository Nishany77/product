"""Channel segmentation: volume vs quality, and LTV:CAC unit economics.

LTV simplification (documented in README): we estimate one pooled expected
subscriber lifetime L (months) from the subscriber retention curve, then value an
acquired user as  conversion_rate(channel) x price x L. Channels are thus compared
primarily on conversion quality and CAC. This is a deliberate first-cut model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .plotting import ACCENT, MUTED, NAVY, SLATE, savefig

WEEKS_PER_MONTH = 4.33


def expected_subscriber_lifetime_months(users: pd.DataFrame,
                                        activity: pd.DataFrame) -> float:
    """Estimate pooled expected subscriber lifetime via average weekly survival."""
    subs = users[users.subscribed].user_id
    sub_act = activity[activity.user_id.isin(subs)]
    curve = sub_act.groupby("week_age").active.mean()
    # average weekly survival ratio across observed weeks (>=1)
    ratios = (curve.values[1:] / curve.values[:-1])
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    weekly_survival = float(np.clip(np.mean(ratios), 0.5, 0.999))
    monthly_churn = 1 - weekly_survival ** WEEKS_PER_MONTH
    return float(1 / monthly_churn)


def channel_table(users: pd.DataFrame, life_months: float,
                  price: float, cac: dict) -> pd.DataFrame:
    g = users.groupby("channel").agg(
        volume=("user_id", "size"),
        activation_rate=("activated", "mean"),
        conversion_rate=("subscribed", "mean"),
    ).reset_index()
    g["volume_share"] = g.volume / g.volume.sum()
    g["ltv_per_user"] = g.conversion_rate * price * life_months
    g["cac"] = g.channel.map(lambda c: cac[c]["cac"])
    g["ltv_cac"] = g.ltv_per_user / g.cac
    return g.sort_values("volume", ascending=False).reset_index(drop=True)


def plot_channel_quality(g: pd.DataFrame, path: str) -> None:
    """Volume bars (context) + activation-rate markers (quality) on a twin axis."""
    import matplotlib.pyplot as plt

    order = g.sort_values("volume", ascending=False)
    x = np.arange(len(order))
    fig, ax1 = plt.subplots(figsize=(8.2, 4.6))
    ax1.bar(x, order.volume, color=MUTED, width=0.6, zorder=2, label="Volume")
    ax1.set_ylabel("Users acquired (volume)", color=SLATE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(order.channel)
    ax1.set_title("Volume \u2260 quality: Paid Social floods the top, activates worst")

    ax2 = ax1.twinx()
    # accent the lowest-activation channel
    worst = order.activation_rate.idxmin()
    colors = [ACCENT if i == worst else NAVY for i in order.index]
    ax2.scatter(x, order.activation_rate, color=colors, s=120, zorder=4)
    for xi, (_, r) in zip(x, order.iterrows()):
        ax2.annotate(f"{r.activation_rate:.0%}", (xi, r.activation_rate),
                     textcoords="offset points", xytext=(0, 10),
                     ha="center", fontsize=9, color=INK_OR(r, worst))
    ax2.set_ylabel("Activation rate", color=NAVY)
    ax2.set_ylim(0, order.activation_rate.max() * 1.5)
    ax2.grid(False)
    savefig(fig, path)


def INK_OR(row, worst_idx):
    return ACCENT if row.name == worst_idx else NAVY


def plot_ltv_cac(g: pd.DataFrame, path: str) -> None:
    import matplotlib.pyplot as plt

    order = g.sort_values("ltv_cac", ascending=True)
    x = np.arange(len(order))
    # accent any channel below the healthy 3x line in red, best in navy
    colors = [ACCENT if v < 3 else NAVY for v in order.ltv_cac]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(x, order.ltv_cac, color=colors, height=0.6, zorder=3)
    ax.set_yticks(x)
    ax.set_yticklabels(order.channel)
    ax.set_xlabel("LTV : CAC ratio")
    ax.set_title("Unit economics by channel (3:1 = healthy benchmark)")
    ax.grid(False)
    ax.axvline(3, color=SLATE, ls="--", lw=1.2)
    ax.text(3.05, -0.4, "3:1 benchmark", color=SLATE, fontsize=9)
    for xi, v in zip(x, order.ltv_cac):
        ax.text(v + 0.1, xi, f"{v:.1f}\u00d7", va="center", fontsize=10)
    ax.margins(x=0.12)
    savefig(fig, path)
