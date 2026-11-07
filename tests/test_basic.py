"""Basic smoke tests for the research prototype."""

from src.data_generator import ACTIONS, GeneratorConfig, generate_dataset, simulate_action_outcome
from src.model import AdaptiveRoutingPolicy
from src.preprocessing import FEATURE_COLUMNS


def test_generator_has_expected_columns():
    df = generate_dataset(GeneratorConfig(n_samples=20, random_state=7))
    assert len(df) == 20
    for col in FEATURE_COLUMNS + ["best_action"]:
        assert col in df.columns


def test_simulator_supports_all_actions():
    df = generate_dataset(GeneratorConfig(n_samples=1, random_state=1))
    row = df.iloc[0]
    for action in ACTIONS:
        outcome = simulate_action_outcome(row, action)
        assert outcome["convergence_time"] > 0
        assert 0 <= outcome["packet_loss"] <= 1


def test_adaptive_policy_predicts_valid_actions():
    df = generate_dataset(GeneratorConfig(n_samples=80, random_state=3))
    model = AdaptiveRoutingPolicy(random_state=3, n_estimators=20)
    model.fit(df[FEATURE_COLUMNS])
    preds = model.predict(df[FEATURE_COLUMNS].head(5))
    assert len(preds) == 5
    assert set(preds).issubset(set(ACTIONS))
