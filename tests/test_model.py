from churnml.data import generate
from churnml.features import FEATURE_COLUMNS
from churnml.model import build_pipeline, evaluate, load, save, train, train_test_split_df


def test_train_returns_a_fitted_pipeline_and_metrics():
    df = generate(n_samples=2000, seed=0)
    pipeline, metrics = train(df, random_state=0)
    assert hasattr(pipeline, "predict")
    assert 0.0 <= metrics.accuracy <= 1.0
    assert 0.0 <= metrics.roc_auc <= 1.0


def test_model_beats_a_random_baseline():
    # the load-bearing ML assertion: on data with a real signal, a
    # trained model's ROC-AUC must be meaningfully above 0.5 (random
    # guessing). This fails if the pipeline is broken, the features
    # are disconnected from the target, or the labels get shuffled.
    # Threshold picked from observed runs at this sample size/seed
    # (0.78), not guessed: 0.70 leaves real margin below that while
    # still being far above the ~0.5 a broken pipeline would produce.
    df = generate(n_samples=8000, seed=0)
    _, metrics = train(df, random_state=0)
    assert metrics.roc_auc > 0.70


def test_evaluate_metrics_are_all_in_valid_range():
    df = generate(n_samples=2000, seed=0)
    X_train, X_test, y_train, y_test = train_test_split_df(df, random_state=0)

    pipeline = build_pipeline(random_state=0)
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    for value in metrics.as_dict().values():
        assert 0.0 <= value <= 1.0


def test_save_and_load_round_trip_preserves_predictions(tmp_path):
    df = generate(n_samples=1000, seed=0)
    pipeline, _ = train(df, random_state=0)

    model_path = tmp_path / "model.joblib"
    save(pipeline, model_path)
    loaded = load(model_path)

    sample = df[FEATURE_COLUMNS].head(20)
    original_predictions = pipeline.predict_proba(sample)[:, 1]
    loaded_predictions = loaded.predict_proba(sample)[:, 1]
    assert (original_predictions == loaded_predictions).all()


def test_save_creates_parent_directories(tmp_path):
    df = generate(n_samples=500, seed=0)
    pipeline, _ = train(df, random_state=0)
    nested_path = tmp_path / "nested" / "dir" / "model.joblib"
    save(pipeline, nested_path)
    assert nested_path.is_file()
