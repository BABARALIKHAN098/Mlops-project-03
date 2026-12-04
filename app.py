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


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "artifacts" / "model.pkl"
PREPROCESSOR_PATH = ROOT_DIR / "artifacts" / "preprocessor.pkl"


def create_app(model=None, preprocessor=None):
    if model is None or preprocessor is None:
        missing_paths = [
            str(path)
            for path, obj in (
                (MODEL_PATH, model),
                (PREPROCESSOR_PATH, preprocessor),
            )
            if obj is None and not path.is_file()
        ]
        if missing_paths:
            raise RuntimeError(
                "Model artifacts are missing: {}. Run `python train_pipeline.py` first."
                .format(", ".join(missing_paths))
            )
        if model is None:
            model = load_object(str(MODEL_PATH))
        if preprocessor is None:
            preprocessor = load_object(str(PREPROCESSOR_PATH))

    categorical_transformer = preprocessor.named_transformers_["cat_pipeline"]
    encoder = categorical_transformer.named_steps["one_hot_encoder"]
    categories = {
        column: [str(value) for value in values]
        for column, values in zip(CATEGORICAL_COLUMNS, encoder.categories_)
    }

    application = Flask(__name__)

    @application.get("/")
    def index():
        return render_template(
            "index.html",
            categorical_columns=CATEGORICAL_COLUMNS,
            numerical_columns=NUMERICAL_COLUMNS,
            categories=categories,
        )

    @application.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @application.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        missing_fields = [column for column in FEATURE_COLUMNS if column not in payload]
        extra_fields = [column for column in payload if column not in FEATURE_COLUMNS]
        if missing_fields or extra_fields:
            return jsonify(
                {
                    "error": "Provide exactly the expected input fields.",
                    "missing_fields": missing_fields,
                    "unexpected_fields": extra_fields,
                }
            ), 400

        for column in CATEGORICAL_COLUMNS:
            value = payload[column]
            if not isinstance(value, str) or value not in categories[column]:
                return jsonify(
                    {
                        "error": "Invalid value for {}.".format(column),
                        "allowed_values": categories[column],
                    }
                ), 400

        values = {}
        for column in NUMERICAL_COLUMNS:
            value = payload[column]
            if isinstance(value, bool):
                return jsonify({"error": "{} must be a number from 0 to 100.".format(column)}), 400
            try:
                number = float(value)
            except (TypeError, ValueError):
                return jsonify({"error": "{} must be a number from 0 to 100.".format(column)}), 400
            if not np.isfinite(number) or not 0 <= number <= 100:
                return jsonify({"error": "{} must be a number from 0 to 100.".format(column)}), 400
            values[column] = number

        row = {column: payload[column] for column in CATEGORICAL_COLUMNS}
        row.update(values)
        features = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        transformed_features = preprocessor.transform(features)
        prediction = float(model.predict(transformed_features)[0])
        return jsonify({"predicted_math_score": round(prediction, 2)})

    return application


application = create_app()


if __name__ == "__main__":
    application.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_PORT", "5000")),
        debug=False,
    )
