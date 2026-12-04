# MLOps Project 03: Student Math Score Prediction

## Train the model

From the project directory, install the dependencies and build the preprocessing
and model artifacts:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 train_pipeline.py
```

The pipeline writes `artifacts\preprocessor.pkl` and `artifacts\model.pkl`.

## Start the Flask app

```powershell
py -3.12 app.py
```

Open <http://127.0.0.1:5000> for the prediction form. The JSON prediction
endpoint is `POST /predict`; `GET /health` reports whether the app is running.

Example request:

```json
{
  "gender": "female",
  "race_ethnicity": "group B",
  "parental_level_of_education": "bachelor's degree",
  "lunch": "standard",
  "test_preparation_course": "completed",
  "reading_score": 72,
  "writing_score": 74
}
```

The prediction response contains a `predicted_math_score` value. The endpoint
accepts reading and writing scores from 0 to 100 and only category values seen
in the training dataset.
