"""
Synthetic data generator for a freemium consumer app ("Lumea", a habit/learning app).

The data is SYNTHETIC but generated from a behaviourally-realistic model calibrated
to published consumer-SaaS benchmarks. The generative model deliberately embeds the
following ground-truth structure, which the analysis is designed to *rediscover*:

  1. The largest funnel leak is at ACTIVATION (onboarding -> activated), not signup.
  2. Completing >= 3 core actions in week 1 is the "aha moment": it sharply lifts
     retention and free->paid conversion (a discoverable "magic number").
  3. Paid Social drives the most volume but the worst activation/LTV ("vanity volume"),
     while Referral is low-volume but the highest quality channel.
  4. A paid-acquisition spike (weeks 9-11) injects a low-quality cohort whose retention
     visibly underperforms in the cohort heatmap.

Run:  python data/generate_data.py
Output: data/users.csv, data/activity.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

N_USERS = 50_000
N_SIGNUP_WEEKS = 26          # users acquired across 26 weekly cohorts
OBS_HORIZON_WEEKS = 12       # we observe up to 12 weeks of retention per user
ACTIVATION_THRESHOLD = 3     # >= 3 core actions in week 1 == "activated"
MONTHLY_PRICE = 299.0        # INR subscription price

# --- Channel definitions -----------------------------------------------------
# quality = relative propensity to engage; cac = blended acquisition cost (INR)
CHANNELS = {
    "Paid Social": {"weight": 0.40, "quality": 0.70, "cac": 220.0},
    "Organic":     {"weight": 0.25, "quality": 1.05, "cac": 15.0},
    "Content/SEO": {"weight": 0.20, "quality": 1.00, "cac": 60.0},
    "Referral":    {"weight": 0.15, "quality": 1.35, "cac": 45.0},
}


def _assign_channels(n: int, signup_week: np.ndarray) -> np.ndarray:
    """Assign acquisition channel; weeks 9-11 are a Paid-Social-heavy spike."""
    names = np.array(list(CHANNELS.keys()))
    base_w = np.array([CHANNELS[c]["weight"] for c in names])
    channels = np.empty(n, dtype=object)

    spike = (signup_week >= 9) & (signup_week <= 11)
    # normal weeks -> base mix
    normal_idx = np.where(~spike)[0]
    channels[normal_idx] = RNG.choice(names, size=normal_idx.size, p=base_w)
    # spike weeks -> heavily skewed to Paid Social (the low-quality channel)
    spike_w = np.array([0.75, 0.10, 0.10, 0.05])
    spike_idx = np.where(spike)[0]
    channels[spike_idx] = RNG.choice(names, size=spike_idx.size, p=spike_w)
    return channels


def generate() -> tuple[pd.DataFrame, pd.DataFrame]:
    # --- user attributes -----------------------------------------------------
    signup_week = RNG.integers(0, N_SIGNUP_WEEKS, size=N_USERS)
    channel = _assign_channels(N_USERS, signup_week)
    device = RNG.choice(["iOS", "Android"], size=N_USERS, p=[0.42, 0.58])
    quality = np.array([CHANNELS[c]["quality"] for c in channel])

    # --- onboarding completion (light, channel-independent leak) -------------
    onboarding_completed = RNG.random(N_USERS) < 0.86

    # --- week-1 core actions (the engagement that drives everything) ---------
    # Negative-binomial-ish: mean scaled by channel quality & onboarding.
    base_lambda = 2.1 * quality * np.where(onboarding_completed, 1.0, 0.35)
    week1_core_actions = RNG.poisson(base_lambda)
    week1_core_actions = np.where(onboarding_completed, week1_core_actions, 0)

    activated = week1_core_actions >= ACTIVATION_THRESHOLD

    # --- free -> paid conversion (strongly gated by activation) --------------
    # activated convert ~28%, non-activated ~4%; small channel modifier.
    p_convert = np.where(activated, 0.28, 0.04) * (0.9 + 0.1 * quality)
    subscribed = RNG.random(N_USERS) < p_convert

    # --- retention lifetime (geometric; flatter curve for activated) ---------
    # weekly churn prob: activated low, non-activated high, subscribers lowest.
    p_churn = np.where(activated, 0.085, 0.34)
    p_churn = np.where(subscribed, p_churn * 0.45, p_churn)
    p_churn = np.clip(p_churn, 0.02, 0.6)
    # lifetime in weeks ~ Geometric(p_churn): number of active weeks beyond week 0
    lifetime_weeks = RNG.geometric(p_churn)  # >= 1

    users = pd.DataFrame(
        {
            "user_id": np.arange(N_USERS),
            "signup_week": signup_week,
            "channel": channel,
            "device": device,
            "onboarding_completed": onboarding_completed,
            "week1_core_actions": week1_core_actions,
            "activated": activated,
            "subscribed": subscribed,
            "lifetime_weeks": lifetime_weeks,
        }
    )

    # --- long activity table: one row per (user, week_age) while active ------
    # week_age 0 = signup week. A user is "active" in week_age k if k <= lifetime,
    # but only observable if (signup_week + k) <= last calendar week.
    last_cal_week = N_SIGNUP_WEEKS - 1
    rows = []
    weeks = np.arange(OBS_HORIZON_WEEKS + 1)
    for uid, sw, life in zip(users.user_id.values, signup_week, lifetime_weeks):
        max_observable = min(OBS_HORIZON_WEEKS, last_cal_week - sw)
        for k in weeks:
            if k > max_observable:
                break  # right-censored: not enough calendar time elapsed
            rows.append((uid, k, 1 if k <= life else 0))
    activity = pd.DataFrame(rows, columns=["user_id", "week_age", "active"])

    return users, activity


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    users, activity = generate()
    users.to_csv(os.path.join(here, "users.csv"), index=False)
    activity.to_csv(os.path.join(here, "activity.csv"), index=False)
    print(f"users.csv:    {len(users):,} rows")
    print(f"activity.csv: {len(activity):,} rows")
    print(f"activation rate: {users.activated.mean():.1%}")
    print(f"free->paid:      {users.subscribed.mean():.1%}")
