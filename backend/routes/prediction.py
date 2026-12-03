import logging
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Blueprint, jsonify, request


logger = logging.getLogger(__name__)
prediction_bp = Blueprint("prediction", __name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "model_pipeline.joblib"
DATASET_DIR = PROJECT_ROOT / "dataset"

MODEL = joblib.load(MODEL_PATH)
PREPROCESSOR = MODEL.named_steps["preprocessor"]
EXPECTED_FEATURES = list(MODEL.feature_names_in_)
CATEGORICAL_FEATURES = list(PREPROCESSOR.transformers_[1][2])
NUMERIC_FEATURES = list(PREPROCESSOR.transformers_[0][2])
ENCODER = PREPROCESSOR.named_transformers_["cat"]
ENCODED_CATEGORIES = {
    feature: set(values.tolist())
    for feature, values in zip(CATEGORICAL_FEATURES, ENCODER.categories_)
}

MEALS = pd.read_csv(DATASET_DIR / "meal_info.csv").to_dict(orient="records")
CENTERS = pd.read_csv(DATASET_DIR / "fulfilment_center_info.csv").to_dict(orient="records")
MEAL_BY_ID = {int(row["meal_id"]): row for row in MEALS}
CENTER_BY_ID = {int(row["center_id"]): row for row in CENTERS}

TRAIN_COLUMNS = ["week", "checkout_price", "base_price"]
TRAIN_DATA = pd.read_csv(DATASET_DIR / "train.csv", usecols=TRAIN_COLUMNS)
COMPETITION_TEST = pd.read_csv(DATASET_DIR / "test.csv", usecols=TRAIN_COLUMNS)
AVAILABLE_PRICES = pd.concat(
    [
        TRAIN_DATA[["checkout_price", "base_price"]],
        COMPETITION_TEST[["checkout_price", "base_price"]],
    ],
    ignore_index=True,
)
WEEK_MIN = int(min(TRAIN_DATA["week"].min(), COMPETITION_TEST["week"].min()))
WEEK_MAX = int(max(TRAIN_DATA["week"].max(), COMPETITION_TEST["week"].max()))
PRICE_BOUNDS = {
    column: (float(AVAILABLE_PRICES[column].min()), float(AVAILABLE_PRICES[column].max()))
    for column in ("checkout_price", "base_price")
}
del TRAIN_DATA, COMPETITION_TEST, AVAILABLE_PRICES

INTEGER_FIELDS = {
    "week",
    "center_id",
    "meal_id",
    "emailer_for_promotion",
    "homepage_featured",
    "city_code",
    "region_code",
}
FLOAT_FIELDS = {
    "checkout_price",
    "base_price",
    "op_area",
    "price_discount_pct",
    "price_ratio",
}
STRING_FIELDS = {"category", "cuisine", "center_type"}


class InputValidationError(ValueError):
    def __init__(self, field, message):
        super().__init__(message)
        self.field = field


def _number(payload, field, integer=False):
    value = payload[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputValidationError(field, "must be a JSON number.")
    if not math.isfinite(value):
        raise InputValidationError(field, "must be a finite number.")
    if integer and not float(value).is_integer():
        raise InputValidationError(field, "must be a whole number.")
    return int(value) if integer else float(value)


def _validate_payload(payload):
    if not isinstance(payload, dict):
        raise InputValidationError("body", "must be a JSON object.")

    provided = set(payload)
    expected = set(EXPECTED_FEATURES)
    missing = sorted(expected - provided)
    unknown = sorted(provided - expected)
    if missing:
        raise InputValidationError("body", f"missing required fields: {', '.join(missing)}.")
    if unknown:
        raise InputValidationError("body", f"unexpected fields: {', '.join(unknown)}.")

    values = {}
    for field in INTEGER_FIELDS:
        values[field] = _number(payload, field, integer=True)
    for field in FLOAT_FIELDS:
        values[field] = _number(payload, field)
    for field in STRING_FIELDS:
        value = payload[field]
        if not isinstance(value, str) or not value.strip():
            raise InputValidationError(field, "must be a non-empty string.")
        values[field] = value.strip()

    if not WEEK_MIN <= values["week"] <= WEEK_MAX:
        raise InputValidationError("week", f"must be between {WEEK_MIN} and {WEEK_MAX}, inclusive.")
    for field, (minimum, maximum) in PRICE_BOUNDS.items():
        if not minimum <= values[field] <= maximum:
            raise InputValidationError(field, f"must be between {minimum:.2f} and {maximum:.2f}, inclusive.")

    for field in ("emailer_for_promotion", "homepage_featured"):
        if values[field] not in {0, 1}:
            raise InputValidationError(field, "must be 0 or 1.")

    center = CENTER_BY_ID.get(values["center_id"])
    if center is None:
        raise InputValidationError("center_id", "is not a known fulfilment centre.")
    meal = MEAL_BY_ID.get(values["meal_id"])
    if meal is None:
        raise InputValidationError("meal_id", "is not a known meal.")

    expected_metadata = {
        "category": meal["category"],
        "cuisine": meal["cuisine"],
        "city_code": int(center["city_code"]),
        "region_code": int(center["region_code"]),
        "center_type": center["center_type"],
        "op_area": float(center["op_area"]),
    }
    for field, expected_value in expected_metadata.items():
        value = values[field]
        if value != expected_value:
            raise InputValidationError(
                field,
                f"does not match the selected {('meal' if field in {'category', 'cuisine'} else 'centre')} metadata.",
            )

    derived = {
        "price_discount_pct": max(
            -1.0,
            min(
                1.0,
                (values["base_price"] - values["checkout_price"]) / values["base_price"],
            ),
        ),
        "price_ratio": max(
            0.0,
            min(2.0, values["checkout_price"] / values["base_price"]),
        ),
    }
    for field, expected_value in derived.items():
        if not math.isclose(values[field], expected_value, rel_tol=1e-7, abs_tol=1e-7):
            raise InputValidationError(field, "does not match the derived price features.")

    for field, allowed_values in ENCODED_CATEGORIES.items():
        if values[field] not in allowed_values:
            raise InputValidationError(field, "is not a category supported by the saved model.")

    return {field: values[field] for field in EXPECTED_FEATURES}


@prediction_bp.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


@prediction_bp.get("/options")
def options():
    return jsonify(
        {
            "features": EXPECTED_FEATURES,
            "week": {"min": WEEK_MIN, "max": WEEK_MAX, "training_max": 116},
            "price_bounds": {
                field: {"min": bounds[0], "max": bounds[1]}
                for field, bounds in PRICE_BOUNDS.items()
            },
            "centers": [
                {
                    "center_id": int(row["center_id"]),
                    "city_code": int(row["city_code"]),
                    "region_code": int(row["region_code"]),
                    "center_type": row["center_type"],
                    "op_area": float(row["op_area"]),
                }
                for row in CENTERS
            ],
            "meals": [
                {
                    "meal_id": int(row["meal_id"]),
                    "category": row["category"],
                    "cuisine": row["cuisine"],
                }
                for row in MEALS
            ],
        }
    )


@prediction_bp.post("/predict")
def predict():
    if not request.is_json:
        return jsonify({"error": {"field": "body", "message": "Content-Type must be application/json."}}), 415

    try:
        values = _validate_payload(request.get_json(silent=True))
        input_frame = pd.DataFrame([values], columns=EXPECTED_FEATURES)
        prediction = float(MODEL.predict(input_frame)[0])
        if not math.isfinite(prediction):
            raise RuntimeError("The model returned a non-finite prediction.")
        return jsonify(
            {
                "prediction": {"num_orders": prediction},
                "model": "Extra Trees Regressor",
                "target": "num_orders",
                "note": (
                    "This is a food-service fulfilment-centre estimate, not a university-specific forecast."
                ),
            }
        )
    except InputValidationError as exc:
        return jsonify({"error": {"field": exc.field, "message": str(exc)}}), 400
    except Exception:
        logger.exception("Prediction request failed.")
        return jsonify(
            {
                "error": {
                    "field": "server",
                    "message": "The prediction could not be completed. Check the server logs.",
                }
            }
        ), 500
