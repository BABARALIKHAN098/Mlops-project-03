from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


def main():
    train_path, test_path = DataIngestion().initiate_data_ingestion()
    train_array, test_array, _ = DataTransformation().initiate_data_transformation(
        train_path, test_path
    )
    metrics = ModelTrainer().initiate_model_trainer(train_array, test_array)
    print("Model training completed.")
    print("Test R2 score: {:.3f}".format(metrics["r2_score"]))
    print("Test mean absolute error: {:.2f}".format(metrics["mean_absolute_error"]))


if __name__ == "__main__":
    main()
