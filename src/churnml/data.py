"""Synthetic customer-churn dataset generator.

No real customer data here, which would carry a licensing and privacy
question a portfolio repo shouldn't take on. Instead this builds a
dataset with a genuine underlying signal (churn probability is a real
function of the features, not noise), so a model trained on it has
something real to learn and its evaluation metrics mean something.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTRACT_TYPES = ["month-to-month", "one-year", "two-year"]


def generate(n_samples: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Generate a synthetic churn dataset with a real underlying signal.

    Churn probability increases with: a month-to-month contract, low
    tenure, frequent support calls, and payment delays. It decreases
    with a long-term contract and an add-on service subscription.
    """
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(0, 73, size=n_samples)
    monthly_charges = rng.normal(70, 25, size=n_samples).clip(15, 200)
    contract_type = rng.choice(CONTRACT_TYPES, size=n_samples, p=[0.55, 0.25, 0.20])
    support_calls = rng.poisson(1.5, size=n_samples)
    payment_delay_days = rng.exponential(3, size=n_samples).astype(int)
    has_addon_service = rng.random(n_samples) < 0.4

    total_charges = tenure_months * monthly_charges + rng.normal(0, 50, size=n_samples)
    total_charges = total_charges.clip(0, None)  # no negative bills

    # two-year is the default/reference case
    contract_weight = np.select(
        [contract_type == "month-to-month", contract_type == "one-year"],
        [1.2, 0.1],
        default=-0.8,
    )

    logit = (
        -1.0
        + contract_weight
        - 0.03 * tenure_months
        + 0.25 * support_calls
        + 0.12 * payment_delay_days
        - 0.4 * has_addon_service.astype(float)
        + 0.004 * (monthly_charges - 70)
    )
    churn_probability = 1 / (1 + np.exp(-logit))
    churned = rng.random(n_samples) < churn_probability

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges.round(2),
            "total_charges": total_charges.round(2),
            "contract_type": contract_type,
            "support_calls": support_calls,
            "payment_delay_days": payment_delay_days,
            "has_addon_service": has_addon_service,
            "churned": churned,
        }
    )
