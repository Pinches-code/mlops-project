import pickle

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor


def create_pipeline():

    preprocessor = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), ["area"]),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                ["district"],
            ),
        ]
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=10, random_state=42)),
        ]
    )


def test_pipeline_prediction_and_save_load(tmp_path):

    X = pd.DataFrame(
        {"area": [40, 50, 60, 70, 80], "district": ["A", "B", "A", "B", "A"]}
    )

    y = [100, 120, 140, 160, 180]

    pipeline = create_pipeline()
    pipeline.fit(X, y)

    transformed = pipeline.named_steps["preprocessor"].transform(X)
    predictions = pipeline.predict(X)

    assert transformed.shape[0] == len(X)
    assert len(predictions) == len(X)

    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    with open(model_path, "rb") as file:
        loaded_pipeline = pickle.load(file)

    loaded_predictions = loaded_pipeline.predict(X)

    assert (predictions == loaded_predictions).all()
