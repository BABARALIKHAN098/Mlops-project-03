
import os
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.components.data_transformation import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERICAL_COLUMNS,
)
from src.utils import load_object


# Project paths
ROOT_DIR = Path(__file__).resolve().parent

MODEL_PATH = ROOT_DIR / "artifacts" / "model.pkl"
PREPROCESSOR_PATH = ROOT_DIR / "artifacts" / "preprocessor.pkl"


def create_app(model=None, preprocessor=None):

    # Load ML artifacts
    if model is None or preprocessor is None:

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}"
            )

        if not PREPROCESSOR_PATH.is_file():
            raise FileNotFoundError(
                f"Preprocessor file not found: {PREPROCESSOR_PATH}"
            )

        if model is None:
            model = load_object(str(MODEL_PATH))

        if preprocessor is None:
            preprocessor = load_object(str(PREPROCESSOR_PATH))

    # Extract categorical encoder information
    try:
        categorical_transformer = (
            preprocessor.named_transformers_["cat_pipeline"]
        )

        encoder = categorical_transformer.named_steps[
            "one_hot_encoder"
        ]

        categories = {
            column: [str(value) for value in values]
            for column, values in zip(
                CATEGORICAL_COLUMNS,
                encoder.categories_,
            )
        }

    except (AttributeError, KeyError, IndexError) as exc:
        raise RuntimeError(
            "Invalid preprocessing pipeline configuration."
        ) from exc

    application = Flask(__name__)

    # Home page
    @application.route("/", methods=["GET"])
    def index():

        return render_template(
            "index.html",
            categorical_columns=CATEGORICAL_COLUMNS,
            numerical_columns=NUMERICAL_COLUMNS,
            categories=categories,
        )

    # Health check
    @application.route("/health", methods=["GET"])
    def health():

        return jsonify({"status": "ok"}), 200

    # Prediction endpoint
    @application.route("/predict", methods=["POST"])
    def predict():

        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return jsonify({
                "error": "Request body must be a JSON object."
            }), 400

        # Validate input fields
        missing_fields = [
            column for column in FEATURE_COLUMNS
            if column not in payload
        ]

        extra_fields = [
            column for column in payload
            if column not in FEATURE_COLUMNS
        ]

        if missing_fields or extra_fields:
            return jsonify({
                "error": "Provide exactly the expected input fields.",
                "missing_fields": missing_fields,
                "unexpected_fields": extra_fields,
            }), 400

        # Validate categorical features
        for column in CATEGORICAL_COLUMNS:

            value = payload[column]

            if (
                not isinstance(value, str)
                or value not in categories[column]
            ):
                return jsonify({
                    "error": f"Invalid value for {column}.",
                    "allowed_values": categories[column],
                }), 400

        # Validate numerical features
        numerical_values = {}

        for column in NUMERICAL_COLUMNS:

            value = payload[column]

            if isinstance(value, bool):
                return jsonify({
                    "error": f"{column} must be a number between 0 and 100."
                }), 400

            try:
                number = float(value)

            except (TypeError, ValueError):
                return jsonify({
                    "error": f"{column} must be a valid number."
                }), 400

            if not np.isfinite(number) or not 0 <= number <= 100:
                return jsonify({
                    "error": f"{column} must be between 0 and 100."
                }), 400

            numerical_values[column] = number

        # Prepare input DataFrame
        input_data = {
            column: payload[column]
            for column in CATEGORICAL_COLUMNS
        }

        input_data.update(numerical_values)

        features = pd.DataFrame(
            [input_data],
            columns=FEATURE_COLUMNS,
        )

        # Transform features
        transformed_features = preprocessor.transform(features)

        # Generate prediction
        prediction = float(
            model.predict(transformed_features)[0]
        )

        if not np.isfinite(prediction):
            application.logger.error(
                "Model generated an invalid prediction."
            )

            return jsonify({
                "error": "Prediction could not be generated."
            }), 500

        return jsonify({
            "predicted_math_score": round(prediction, 2)
        }), 200

    return application


# Initialize Flask application
application = create_app()


# Run application
if __name__ == "__main__":

    application.run(
        host=os.environ.get("FLASK_HOST", "0.0.0.0"),
        port=int(
            os.environ.get(
                "PORT",
                os.environ.get("FLASK_PORT", "5000")
            )
        ),
        debug=False,
    )
