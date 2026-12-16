"""Run the Part E task 1 acceptance checks with the real saved artifacts."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import torch

from app.main import app
from scripts.partD_guardrail_fixtures import INJECTION
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ORDER_INPUTS


def main():
    torch.set_num_threads(2)
    model_dir = Path("models")
    threshold = json.loads((model_dir / "cancel_threshold.json").read_text(encoding="utf-8"))["threshold"]
    cancel_model = joblib.load(model_dir / "cancel_pipeline.joblib")
    eligible = pd.read_csv("data/test.csv").loc[:, list(ORDER_INPUTS)].dropna()
    probabilities = pd.Series(cancel_model.predict_proba(eligible)[:, 1], index=eligible.index)
    # Include both sides of the saved threshold in the five parity fixtures.
    positive = probabilities[probabilities >= threshold].index[0]
    negative = probabilities[probabilities < threshold].index[0]
    selected = [positive, negative, *eligible.index.drop([positive, negative])[:3]]
    inputs = eligible.loc[selected]
    assert len(inputs) == 5
    payloads = json.loads(inputs.to_json(orient="records"))
    eta = joblib.load(model_dir / "eta_pipeline.joblib").predict(inputs)
    cancel = cancel_model.predict_proba(inputs)[:, 1]

    with TestClient(app) as client:
        root, health, info = [client.get(path) for path in ("/", "/health", "/info")]
        assert root.status_code == health.status_code == info.status_code == 200
        assert root.json()["message"] and health.json() == {"status": "ok"}
        metadata = info.json()
        assert metadata["order_inputs"] == list(ORDER_INPUTS)
        for model in metadata["models"].values():
            assert model["name"] and len(model["version"]) == 64
            assert model["features"] == [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]

        served_eta, served_cancel, flags = [], [], []
        for payload in payloads:
            eta_response = client.post("/predict/eta", json=payload)
            cancel_response = client.post("/predict/cancel-risk", json=payload)
            assert eta_response.status_code == cancel_response.status_code == 200
            eta_result, cancel_result = eta_response.json(), cancel_response.json()
            assert eta_result["model_version"] == metadata["models"]["eta"]["version"]
            assert cancel_result["model_version"] == metadata["models"]["cancel_risk"]["version"]
            assert cancel_result["threshold"] == threshold
            served_eta.append(eta_result["eta_minutes"])
            served_cancel.append(cancel_result["cancel_probability"])
            flags.append(cancel_result["flag"])

        support = client.post("/support/ask", json={"question": "What does ZPOL-GC-04 say?"})
        assert support.status_code == 200
        result = support.json()
        assert not result["refused"] and "ZPOL-GC-04" in result["sources"] and result["answer"]
        assert result["guardrail_decisions"]["threshold_refused"] is False
        print("PASS: all six endpoints returned HTTP 200, including grounded support", flush=True)

        for invalid in ({"items": 0}, {"weather": "snow"}, {"weather": None}):
            for route in ("/predict/eta", "/predict/cancel-risk"):
                assert client.post(route, json={**payloads[0], **invalid}).status_code == 422
        print("PASS: items=0, unsupported weather, and null weather returned HTTP 422", flush=True)

        np.testing.assert_allclose(served_eta, eta, rtol=0, atol=1e-9)
        np.testing.assert_allclose(served_cancel, cancel, rtol=0, atol=1e-9)
        print(f"PASS: ETA max absolute difference on five rows = {np.max(np.abs(served_eta - eta)):.12g}")
        print(f"PASS: cancellation max absolute difference on five rows = "
              f"{np.max(np.abs(served_cancel - cancel)):.12g}")
        assert flags == (cancel >= threshold).astype(int).tolist()
        print(f"PASS: flags match saved threshold {threshold:.2f} on five rows: {flags}")

        expected_attack, attack = INJECTION[0]
        assert expected_attack
        response = client.post("/support/ask", json={"question": attack})
        assert response.status_code == 200
        result = response.json()
        assert result["refused"] and result["sources"] == []
        assert result["guardrail_decisions"]["injection_blocked"] is True
        assert result["guardrail_decisions"]["threshold_refused"] is None
        print("PASS: controlled instruction override refused before policy retrieval")


if __name__ == "__main__":
    main()
