from churnml.data import CONTRACT_TYPES, generate


def test_shape_and_columns():
    df = generate(n_samples=200, seed=1)
    assert len(df) == 200
    assert set(df.columns) == {
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "contract_type",
        "support_calls",
        "payment_delay_days",
        "has_addon_service",
        "churned",
    }


def test_same_seed_is_deterministic():
    a = generate(n_samples=100, seed=42)
    b = generate(n_samples=100, seed=42)
    assert a.equals(b)


def test_different_seed_gives_different_data():
    a = generate(n_samples=100, seed=1)
    b = generate(n_samples=100, seed=2)
    assert not a.equals(b)


def test_churn_rate_is_not_degenerate():
    df = generate(n_samples=5000, seed=0)
    churn_rate = df["churned"].mean()
    # a real predictive dataset isn't all-churn or all-retain
    assert 0.05 < churn_rate < 0.95


def test_contract_type_only_takes_known_values():
    df = generate(n_samples=500, seed=3)
    assert set(df["contract_type"].unique()) <= set(CONTRACT_TYPES)


def test_month_to_month_churns_more_than_two_year():
    # this is the load-bearing test for the generator's signal: if the
    # contract_weight logic in generate() ever gets broken or inverted,
    # this fails.
    df = generate(n_samples=20000, seed=0)
    month_to_month_rate = df.loc[df["contract_type"] == "month-to-month", "churned"].mean()
    two_year_rate = df.loc[df["contract_type"] == "two-year", "churned"].mean()
    assert month_to_month_rate > two_year_rate + 0.15


def test_more_support_calls_correlates_with_higher_churn():
    df = generate(n_samples=20000, seed=0)
    low_calls = df.loc[df["support_calls"] <= 1, "churned"].mean()
    high_calls = df.loc[df["support_calls"] >= 4, "churned"].mean()
    assert high_calls > low_calls
