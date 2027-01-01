from app.ml.model_loader import load_metadata
from app.ml.predictor import get_risk_bucket, get_risk_thresholds, predict_attrition_probability


def test_attrition_prediction_returns_real_probability(sample_employee_payload):
    probability = predict_attrition_probability(sample_employee_payload)
    assert isinstance(probability, float)
    assert 0.0 <= probability <= 1.0


def test_risk_thresholds_match_metadata():
    metadata = load_metadata()
    low_max, high_min = get_risk_thresholds()
    assert low_max == metadata["decision_threshold"] == 0.40
    assert high_min == metadata["risk_thresholds"]["high_min"] == 0.70


def test_risk_level_assigned_correctly():
    assert get_risk_bucket(0.0) == "Low"
    assert get_risk_bucket(0.39) == "Low"
    assert get_risk_bucket(0.3999) == "Low"
    assert get_risk_bucket(0.40) == "Medium"
    assert get_risk_bucket(0.69) == "Medium"
    assert get_risk_bucket(0.70) == "High"
    assert get_risk_bucket(0.90) == "High"
    assert get_risk_bucket(1.0) == "High"
