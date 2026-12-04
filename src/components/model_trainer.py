import os
import sys
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            x_train = np.asarray(train_array[:, :-1], dtype=float)
            y_train = np.asarray(train_array[:, -1], dtype=float)
            x_test = np.asarray(test_array[:, :-1], dtype=float)
            y_test = np.asarray(test_array[:, -1], dtype=float)

            model = RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(x_train, y_train)

            predictions = model.predict(x_test)
            metrics = {
                "r2_score": float(r2_score(y_test, predictions)),
                "mean_absolute_error": float(mean_absolute_error(y_test, predictions)),
            }

            save_object(self.model_trainer_config.trained_model_file_path, model)
            logging.info("Saved model to %s", self.model_trainer_config.trained_model_file_path)
            logging.info("Test metrics: %s", metrics)
            return metrics
        except Exception as e:
            raise CustomException(e, sys)