from churnml.data import generate
from churnml.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
)


def test_output_width_matches_numeric_plus_onehot_plus_boolean():
    df = generate(n_samples=300, seed=0)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(df)

    n_categories = df["contract_type"].nunique()
    expected_width = len(NUMERIC_FEATURES) + n_categories + len(BOOLEAN_FEATURES)
    assert transformed.shape == (300, expected_width)


def test_numeric_columns_are_standardized():
    df = generate(n_samples=2000, seed=0)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(df)

    numeric_block = transformed[:, : len(NUMERIC_FEATURES)]
    means = numeric_block.mean(axis=0)
    stds = numeric_block.std(axis=0)
    assert (abs(means) < 1e-6).all()
    assert (abs(stds - 1.0) < 1e-6).all()


def test_unknown_category_at_predict_time_does_not_raise():
    df = generate(n_samples=300, seed=0)
    preprocessor = build_preprocessor()
    preprocessor.fit(df)

    unseen = df.iloc[[0]].copy()
    unseen["contract_type"] = "lifetime-plan"  # never seen during fit
    transformed = preprocessor.transform(unseen)
    assert transformed.shape[0] == 1


def test_feature_column_lists_do_not_overlap():
    all_lists = [NUMERIC_FEATURES, CATEGORICAL_FEATURES, BOOLEAN_FEATURES]
    seen = set()
    for columns in all_lists:
        for column in columns:
            assert column not in seen
            seen.add(column)
