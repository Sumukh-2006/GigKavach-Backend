"""
ml/xgboost_loader.py
─────────────────────────────────────────────────────────
XGBoost Model Loader & Inference Helper

Provides utilities to load the trained payout model and make predictions
with proper feature validation and error handling.
"""

import os
import json
import pickle
import logging
from typing import Dict, List, Optional, Union
import pandas as pd
import numpy as np

logger = logging.getLogger("gigkavach.xgboost_loader")

# Model paths — relative to THIS file so they work on any host incl. Render
_ML_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_ML_DIR)
MODEL_PATH = os.path.join(_REPO_ROOT, "model_artifacts", "v3", "xgboost_payout_v3.pkl")
METADATA_PATH = os.path.join(_REPO_ROOT, "model_artifacts", "v3", "xgboost_metadata_v3.json")

# Global model cache
_MODEL_CACHE = None
_METADATA_CACHE = None
_MODEL_AVAILABLE = None  # None = not yet checked, True/False after first call

# ── Fallback metadata used when real metadata file is absent ──────────────────
_FALLBACK_METADATA = {
    "model_name": "FallbackLinearModel",
    "created_at": "2026-01-01T00:00:00",
    "hyperparameters": {},
    "metrics": {
        "test": {"r2": 0.70, "mae": 0.50},
        "feature_importance": {},
    },
    "performance": {"test": {"r2": 0.70}},
    "cross_validation": {"best_cv_r2": 0.70},
    "training": {
        "features": [
            "dci_score", "baseline_earnings", "hour_of_day", "day_of_week",
            "city_Chennai", "city_Delhi", "city_Mumbai",
            "zone_density_Low", "zone_density_Mid",
            "shift_Morning", "shift_Night",
            "disruption_type_Heatwave", "disruption_type_Rain",
            "disruption_type_Traffic_Gridlock",
            "dci_x_disruption_type_Rain", "dci_x_disruption_type_Heatwave",
            "dci_x_disruption_type_Traffic_Gridlock",
            "dci_x_shift_Morning", "dci_x_shift_Night",
            "zone_density_Mid_x_dci",
        ],
    },
}


def load_model():
    """Load XGBoost model from disk (cached). Returns None if model file is absent."""
    global _MODEL_CACHE, _MODEL_AVAILABLE

    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if _MODEL_AVAILABLE is False:
        return None

    if not os.path.exists(MODEL_PATH):
        logger.warning(
            f"⚠️  XGBoost model file not found at {MODEL_PATH}. "
            "Using heuristic fallback multiplier. "
            "Deploy model_artifacts/v3/xgboost_payout_v3.pkl for full ML predictions."
        )
        _MODEL_AVAILABLE = False
        return None

    try:
        with open(MODEL_PATH, "rb") as f:
            _MODEL_CACHE = pickle.load(f)
        _MODEL_AVAILABLE = True
        logger.info(f"✅ XGBoost payout model loaded: {MODEL_PATH}")
        return _MODEL_CACHE
    except Exception as e:
        logger.error(f"Failed to load XGBoost model: {str(e)}")
        _MODEL_AVAILABLE = False
        return None


def load_metadata() -> Dict:
    """Load model metadata (cached). Returns fallback metadata if file is absent."""
    global _METADATA_CACHE

    if _METADATA_CACHE is not None:
        return _METADATA_CACHE

    if not os.path.exists(METADATA_PATH):
        logger.warning(f"Metadata file not found at {METADATA_PATH}. Using fallback metadata.")
        _METADATA_CACHE = _FALLBACK_METADATA
        return _METADATA_CACHE

    try:
        with open(METADATA_PATH, "r") as f:
            _METADATA_CACHE = json.load(f)
        logger.info(f"✅ Model metadata loaded: {METADATA_PATH}")
        return _METADATA_CACHE
    except Exception as e:
        logger.error(f"Failed to load metadata: {str(e)}")
        _METADATA_CACHE = _FALLBACK_METADATA
        return _METADATA_CACHE


def get_feature_names() -> List[str]:
    """Get expected feature names from metadata."""
    metadata = load_metadata()
    # Features are nested in metadata['training']['features'] for v3
    return metadata['training']['features']


def extract_features(
    dci_score: float,
    baseline_earnings: float,
    hour_of_day: int,
    day_of_week: int,
    city: str,
    zone_density: str,
    shift: str,
    disruption_type: str
) -> Dict:
    """
    Build the complete 20-feature dict from raw inputs.
    
    Automatically encodes categorical variables and computes all 6 interaction terms.
    Use this in payout_service.py — never construct features manually.
    
    Args:
        dci_score: Disruption Composite Index (0-100)
        baseline_earnings: Daily baseline earnings (₹)
        hour_of_day: Hour of disruption (0-23)
        day_of_week: Day of week (0=Monday, 6=Sunday)
        city: City name ('Chennai', 'Delhi', 'Mumbai')
        zone_density: Geographic density ('High', 'Mid', 'Low')
        shift: Worker shift ('Morning', 'Night')
        disruption_type: Type of disruption ('Rain', 'Heatwave', 'Traffic_Gridlock', 'Flood')
        
    Returns:
        Dict with 20 features ready for predict_multiplier()
        
    Example:
        >>> features = extract_features(
        ...     dci_score=78,
        ...     baseline_earnings=850,
        ...     hour_of_day=19,
        ...     day_of_week=4,
        ...     city='Mumbai',
        ...     zone_density='Mid',
        ...     shift='Night',
        ...     disruption_type='Rain'
        ... )
        >>> multiplier = predict_multiplier(features)
    """
    # One-hot encoding for cities
    city_Chennai = int(city == 'Chennai')
    city_Delhi = int(city == 'Delhi')
    city_Mumbai = int(city == 'Mumbai')
    
    # One-hot encoding for zone density
    zone_Low = int(zone_density == 'Low')
    zone_Mid = int(zone_density == 'Mid')
    # zone_High is implicit (if Low=0 and Mid=0, then High=1)
    
    # One-hot encoding for shift
    shift_Morning = int(shift == 'Morning')
    shift_Night = int(shift == 'Night')
    # shift_Evening is implicit
    
    # One-hot encoding for disruption type
    type_Heatwave = int(disruption_type == 'Heatwave')
    type_Rain = int(disruption_type == 'Rain')
    type_Traffic = int(disruption_type == 'Traffic_Gridlock')
    # type_Flood is implicit
    
    # Build feature dict with all 20 features
    return {
        # Numerical features (4)
        'dci_score': float(dci_score),
        'baseline_earnings': float(baseline_earnings),
        'hour_of_day': int(hour_of_day),
        'day_of_week': int(day_of_week),
        
        # One-hot encoded categorical (10)
        'city_Chennai': city_Chennai,
        'city_Delhi': city_Delhi,
        'city_Mumbai': city_Mumbai,
        'zone_density_Low': zone_Low,
        'zone_density_Mid': zone_Mid,
        'shift_Morning': shift_Morning,
        'shift_Night': shift_Night,
        'disruption_type_Heatwave': type_Heatwave,
        'disruption_type_Rain': type_Rain,
        'disruption_type_Traffic_Gridlock': type_Traffic,
        
        # Interaction features (6)
        # DCI × Disruption Type interactions
        'dci_x_disruption_type_Rain': dci_score * type_Rain,
        'dci_x_disruption_type_Heatwave': dci_score * type_Heatwave,
        'dci_x_disruption_type_Traffic_Gridlock': dci_score * type_Traffic,
        
        # DCI × Shift interactions
        'dci_x_shift_Morning': dci_score * shift_Morning,
        'dci_x_shift_Night': dci_score * shift_Night,
        
        # Zone Density × DCI interaction
        'zone_density_Mid_x_dci': zone_Mid * dci_score,
    }


def get_model_info() -> Dict:
    """Get model info: hyperparams, metrics, creation date."""
    metadata = load_metadata()
    return {
        'name': metadata['model_name'],
        'created_at': metadata['created_at'],
        'hyperparameters': metadata['hyperparameters'],
        'test_r2': metadata['metrics']['test']['r2'],
        'test_mae': metadata['metrics']['test']['mae'],
        'cv_r2': metadata['cross_validation']['best_cv_r2'],
    }


def validate_features(features_df: pd.DataFrame) -> bool:
    """
    Validate that all required features are present in DataFrame.
    
    Args:
        features_df: DataFrame with features
        
    Returns:
        True if all features present, raises ValueError otherwise
    """
    required_features = set(get_feature_names())
    provided_features = set(features_df.columns)
    
    missing = required_features - provided_features
    extra = provided_features - required_features
    
    if missing:
        raise ValueError(f"Missing features: {missing}")
    
    if extra:
        logger.warning(f"Extra features (will be ignored): {extra}")
    
    return True


def predict_multiplier(
    features: Union[Dict, pd.DataFrame],
    validate: bool = True,
    check_drift: bool = True
) -> Union[float, np.ndarray]:
    """
    Predict payout multiplier(s).
    Falls back to a DCI-linear heuristic when trained model is absent.
    """
    model = load_model()

    # ── Fallback: model file not available ───────────────────────────────────
    if model is None:
        if isinstance(features, dict):
            dci = float(features.get("dci_score", 65))
        else:
            dci = float(features["dci_score"].iloc[0]) if hasattr(features, "iloc") else 65.0
        # Linear heuristic: multiplier scales from 1.0 at DCI=0 to 3.0 at DCI=100
        heuristic = 1.0 + (dci / 100.0) * 2.0
        heuristic = round(float(np.clip(heuristic, 1.0, 5.0)), 3)
        logger.debug(f"[FALLBACK] Heuristic multiplier={heuristic} for DCI={dci}")
        return heuristic

    feature_names = get_feature_names()

    # Convert to DataFrame if dict
    if isinstance(features, dict):
        X = pd.DataFrame([features])
        is_single = True
    else:
        X = features.copy()
        is_single = False

    if validate:
        validate_features(X)
    if check_drift:
        _check_input_drift(X)

    X = X[feature_names]
    predictions = model.predict(X)
    predictions = np.clip(predictions, 1.0, 5.0)

    return float(predictions[0]) if is_single else predictions


def _check_input_drift(features_df: pd.DataFrame) -> None:
    """
    Check if feature values are within training distribution bounds.
    Logs warnings if potential distribution drift detected.
    
    This helps identify when production conditions diverge from training
    (e.g., sustained high DCI during monsoon, unusual hour patterns).
    """
    # Training bounds estimated from synthetic data generation
    training_bounds = {
        'dci_score': (0, 100),
        'baseline_earnings': (100, 2500),
        'hour_of_day': (0, 23),
        'day_of_week': (0, 6),
    }
    
    for feat, (low, high) in training_bounds.items():
        if feat in features_df.columns:
            col = features_df[feat]
            out_of_bounds = ((col < low) | (col > high)).sum()
            if out_of_bounds > 0:
                pct = 100 * out_of_bounds / len(features_df)
                logger.warning(
                    f"Input drift detected: {feat} has {out_of_bounds} values "
                    f"({pct:.1f}%) outside training range [{low}, {high}]"
                )


def predict_with_confidence(features: Union[Dict, pd.DataFrame]) -> Dict:
    """
    Predict multiplier with confidence metrics (v3-calibrated).
    
    Confidence based on model's actual test R²=0.8127 (v3).
    
    Thresholds (updated for v3):
      - confidence > 0.70: High confidence (safe to deploy)
      - confidence > 0.60: Moderate confidence (review if unusual)
      - confidence <= 0.60: Low confidence (escalate for manual review)
    
    Returns dict with:
      - multiplier: Predicted payout multiplier
      - confidence: Based on model's test R² and prediction rarity
      - recommendation: String assessment
      
    Example:
        >>> result = predict_with_confidence(features)
        >>> print(f"Predict: {result['multiplier']:.2f}")
        >>> print(f"Confidence: {result['confidence']:.1%}")
    """
    multiplier = predict_multiplier(features, validate=False)
    metadata = load_metadata()

    # Support both 'performance' and 'metrics.test' key names
    perf = metadata.get("performance", metadata.get("metrics", {}))
    test_r2 = perf.get("test", {}).get("r2", 0.70)

    # Base confidence from model R² (conservative factor 0.95)
    confidence = test_r2 * 0.95

    # When model file is absent, multiplier came from heuristic — reduce confidence
    if load_model() is None:
        confidence = 0.50
        recommendation = "⚠️ Running in heuristic fallback mode — deploy ML model for accurate predictions"
    else:
        if multiplier > 3.5:
            confidence *= 0.80
        elif multiplier < 1.3:
            confidence *= 0.95
        else:
            confidence *= 0.90

        if confidence > 0.70:
            recommendation = "✅ High confidence prediction (safe to deploy)"
        elif confidence > 0.60:
            recommendation = "⚠️ Moderate confidence, review if unusual claim amount"
        else:
            recommendation = "❌ Low confidence, escalate for manual review"

    return {
        "multiplier": round(multiplier, 3),
        "confidence": round(confidence, 3),
        "recommendation": recommendation,
        "model_r2": round(test_r2, 3),
    }



def batch_predict(features_df: pd.DataFrame, batch_size: int = 1000) -> np.ndarray:
    """
    Predict for large batch of features efficiently.
    
    Args:
        features_df: DataFrame with all features
        batch_size: Process in chunks (for memory efficiency)
        
    Returns:
        Array of predictions
    """
    model = load_model()
    feature_names = get_feature_names()
    
    # Validate
    validate_features(features_df)
    
    # Ensure correct order
    X = features_df[feature_names].copy()
    
    # Batch prediction
    all_predictions = []
    for i in range(0, len(X), batch_size):
        batch = X.iloc[i:i+batch_size]
        preds = model.predict(batch)
        preds = np.clip(preds, 1.0, 5.0)
        all_predictions.extend(preds)
    
    return np.array(all_predictions)


def get_feature_importance() -> Dict[str, float]:
    """Get feature importance rankings."""
    metadata = load_metadata()
    return metadata['metrics']['feature_importance']


def describe_features() -> str:
    """Print human-readable feature descriptions for all 20 v3 features."""
    feature_names = get_feature_names()
    
    descriptions = {
        # Numerical features (4)
        'dci_score': 'Disruption Composite Index (0–100)',
        'baseline_earnings': 'Daily baseline earnings (₹100–₹2500)',
        'hour_of_day': 'Hour of disruption (0–23, 24-hour format)',
        'day_of_week': 'Day of week (0=Mon, 1=Tue, ..., 6=Sun)',
        
        # One-hot encoded categorical features (10)
        'city_Chennai': 'Binary: 1 if Chennai, 0 else',
        'city_Delhi': 'Binary: 1 if Delhi, 0 else',
        'city_Mumbai': 'Binary: 1 if Mumbai, 0 else',
        'zone_density_Low': 'Binary: 1 if outskirt/low-density zone, 0 else',
        'zone_density_Mid': 'Binary: 1 if suburban/mid-density zone, 0 else',
        'shift_Morning': 'Binary: 1 if morning shift, 0 else',
        'shift_Night': 'Binary: 1 if night shift, 0 else',
        'disruption_type_Heatwave': 'Binary: 1 if heatwave, 0 else',
        'disruption_type_Rain': 'Binary: 1 if rain, 0 else',
        'disruption_type_Traffic_Gridlock': 'Binary: 1 if traffic gridlock, 0 else',
        
        # Interaction features (6) - NEW in v3
        'dci_x_disruption_type_Rain': 'DCI × Rain severity interaction',
        'dci_x_disruption_type_Heatwave': 'DCI × Heatwave severity interaction',
        'dci_x_disruption_type_Traffic_Gridlock': 'DCI × Traffic severity interaction',
        'dci_x_shift_Morning': 'DCI × Morning shift vulnerability interaction',
        'dci_x_shift_Night': 'DCI × Night shift vulnerability interaction (20.73% importance!)',
        'zone_density_Mid_x_dci': 'Zone density × DCI resilience interaction',
    }
    
    output = "\n📋 XGBoost Model v3 — Feature Descriptions (20 features)\n"
    output += "="*70 + "\n"
    output += "NUMERICAL (4):\n"
    for feature in feature_names[:4]:
        output += f"  {feature:35s} {descriptions.get(feature, 'N/A')}\n"
    output += "\nONE-HOT ENCODED CATEGORICAL (10):\n"
    for feature in feature_names[4:14]:
        output += f"  {feature:35s} {descriptions.get(feature, 'N/A')}\n"
    output += "\nINTERACTION TERMS (6, NEW in v3):\n"
    for feature in feature_names[14:]:
        output += f"  {feature:35s} {descriptions.get(feature, 'N/A')}\n"
    output += "="*70 + "\n"
    
    return output


# ──────────────────────────────────────────────────────────
# Example Usage (Run this module directly to test)
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(describe_features())
    
    print("\n📊 Model Info:")
    info = get_model_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    print("\n📈 Feature Importance (Top 5):")
    importance = get_feature_importance()
    for i, (feature, score) in enumerate(sorted(importance.items(), key=lambda x: -x[1])[:5], 1):
        print(f"  {i}. {feature}: {score:.4f}")
    
    print("\n🧪 Example Prediction (using extract_features helper):")
    # NEW: Use extract_features() to build features automatically
    # This ensures all 20 v3 features are created correctly
    features = extract_features(
        dci_score=78,
        baseline_earnings=850,
        hour_of_day=19,
        day_of_week=4,
        city='Mumbai',
        zone_density='Mid',
        shift='Night',
        disruption_type='Rain'
    )
    
    print(f"  Features dict (20 features):")
    for key, value in features.items():
        if isinstance(value, float):
            print(f"    {key}: {value:.2f}")
        else:
            print(f"    {key}: {value}")
    
    result = predict_with_confidence(features)
    print(f"\n  Predicted Multiplier: {result['multiplier']:.3f}")
    print(f"  Confidence: {result['confidence']:.1%}")
    print(f"  {result['recommendation']}")
    print(f"  Model Test R²: {result['model_r2']:.3f}")
    
    # Example full payout calculation
    baseline = 850
    duration_minutes = 240
    payout = baseline * (duration_minutes / 480) * result['multiplier']
    print(f"\n💰 Full Payout Calculation:")
    print(f"  Baseline: ₹{baseline}")
    print(f"  Duration factor: {duration_minutes}/480 = {duration_minutes/480:.2f}")
    print(f"  Multiplier: {result['multiplier']:.3f}")
    print(f"  Final payout: ₹{payout:.2f}")
