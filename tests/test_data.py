import pandas as pd
from sklearn.model_selection import train_test_split


def test_data_preparation():

    df = pd.DataFrame(
        {
            "listing_id": [1, 2, 3, 4, 5],
            "snapshot_date": ["2024-01-01"] * 5,
            "area": [40, 50, 60, 70, 80],
            "price": [100, 120, 140, 160, 180],
        }
    )

    df = df.drop(columns=["listing_id", "snapshot_date"])

    X = df.drop(columns=["price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    assert "listing_id" not in X.columns
    assert "snapshot_date" not in X.columns
    assert len(X_train) + len(X_test) == len(df)
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
