import sys
import os
import pandas as pd
import numpy as np
from dataclasses import dataclass
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.exception import CustomException
from src.logger import logging

from src.utils import save_object


NUMERICAL_COLUMNS = ["writing_score", "reading_score"]
CATEGORICAL_COLUMNS = [
    "gender",
    "race_ethnicity",
    "parental_level_of_education",
    "lunch",
    "test_preparation_course",
]
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERICAL_COLUMNS


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")


class DataTransformation:
    def __init__(self):
        # Load the config so we know where to save the preprocessor
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        try:
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder()),
                    ("scaler", StandardScaler(with_mean=False)),
                ]
            )

            logging.info("Categorical columns: %s", CATEGORICAL_COLUMNS)
            logging.info("Numerical columns: %s", NUMERICAL_COLUMNS)

            preprocessor = ColumnTransformer(
                [
                    ("num_pipeline", num_pipeline, NUMERICAL_COLUMNS),
                    ("cat_pipeline", cat_pipeline, CATEGORICAL_COLUMNS),
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Read train and test data completed")

            preprocessor = self.get_data_transformer_object()
            target_column_name = "math_score"
            required_columns = set(FEATURE_COLUMNS + [target_column_name])
            for name, frame in (("train", train_df), ("test", test_df)):
                missing_columns = required_columns.difference(frame.columns)
                if missing_columns:
                    raise ValueError(
                        "{} data is missing columns: {}".format(
                            name, ", ".join(sorted(missing_columns))
                        )
                    )

            input_feature_train_df = train_df[FEATURE_COLUMNS]
            input_feature_test_df = test_df[FEATURE_COLUMNS]
            target_feature_train_df = train_df[target_column_name]
            target_feature_test_df = test_df[target_column_name]

            logging.info("Fitting preprocessing on training features")
            input_feature_train_arr = preprocessor.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor.transform(input_feature_test_df)

            train_arr = np.c_[input_feature_train_arr, target_feature_train_df.to_numpy()]
            test_arr = np.c_[input_feature_test_arr, target_feature_test_df.to_numpy()]

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessor,
            )
            logging.info(
                "Saved preprocessing object to %s",
                self.data_transformation_config.preprocessor_obj_file_path,
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )

        except Exception as e:
            raise CustomException(e, sys)