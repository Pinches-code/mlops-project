import pickle
import sys

from fastapi.testclient import TestClient


class DummyModel:

    def predict(self, data):
        return [150.0]


def test_predict_endpoint(tmp_path, monkeypatch):

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()

    model_path = artifacts_dir / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(DummyModel(), file)

    monkeypatch.chdir(tmp_path)

    sys.modules.pop("src.api", None)

    from src.api import app

    client = TestClient(app)

    response = client.post("/predict", json={"area": 50, "district": "A"})

    assert response.status_code == 200
    assert response.json() == {"prediction": 150.0}

    sys.modules.pop("src.api", None)
