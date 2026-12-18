"""Run from the project root with no other writers to the prediction log."""

from datetime import datetime
import json
from statistics import quantiles
from tempfile import TemporaryDirectory
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from app.main import app
from mlops.drift import classify, compare, markdown, shifted_copy, weather_counts
from mlops.monitoring import LOG, Monitor
from src.features import ORDER_INPUTS


def check_drift(train, test):
    original = test.copy()
    shifted = shifted_copy(test)
    pd.testing.assert_frame_equal(test, original)
    assert shifted.distance_km.isna().equals(test.distance_km.isna())
    np.testing.assert_allclose((shifted.distance_km - test.distance_km).dropna(), 4)
    assert weather_counts(train.weather)[3] == 193
    assert weather_counts(test.weather).tolist()[-2:] == [184, 46]
    counts = weather_counts(shifted.weather)
    assert counts[2] == round(len(test) * 0.25) and counts[3] < 46
    print(f"Heavy rain: 184 -> {counts[2]} of {len(test)}, missing weather: 46 -> {counts[3]}")
    base, changed = compare(train, test), compare(train, shifted)
    for title, table in [("Original", base), ("Shifted", changed)]:
        print(title)
        print(markdown(table))
        assert table.loc["promo_used", "bins"] == 1 and table.loc["promo_used", "psi"] == 0
        assert table.loc["weather", "bins"] == 4 and np.isfinite(table.psi).all()
    assert base.psi.max() <= 0.2 and changed.loc["distance_km", "psi"] > 0.2
    assert classify(0.1) == classify(0.2) == "Monitor"


def check_metrics(test):
    # Exercise error handling separately, without sending an extra HTTP request.
    with TemporaryDirectory() as tmp:
        probe = Monitor(Path(tmp) / "probe.jsonl")
        probe.record("/predict/cancel-risk", "test", None, None, 1.0)
        assert probe.snapshot() == dict(predictions=0, errors=1, flag_rate=None, latency_ms=[1.0])

    inputs = test.loc[:, ORDER_INPUTS].dropna().sample(n=200, random_state=42)
    offset = LOG.stat().st_size if LOG.exists() else 0
    flags, expected = [], []
    with TestClient(app) as client:
        for i, payload in enumerate(json.loads(inputs.to_json(orient="records"))):
            cancel = i % 5 < 3
            path = "/predict/cancel-risk" if cancel else "/predict/eta"
            response = client.post(path, json=payload)
            assert response.status_code == 200
            body = response.json()
            prediction = body["flag" if cancel else "eta_minutes"]
            if cancel:
                flags.append(prediction)
                assert app.state.monitor.snapshot()["flag_rate"] == np.mean(flags[-100:])
            expected.append((path, body["model_version"], prediction))
        metrics = app.state.monitor.snapshot()

    with LOG.open("rb") as stream:
        stream.seek(offset)
        lines = stream.read().decode("utf-8").splitlines()
    assert len(lines) == metrics["predictions"] == 200 and metrics["errors"] == 0
    assert len(flags) == 120 and metrics["flag_rate"] == sum(flags[-100:]) / 100
    times = []
    for line, result in zip(lines, expected, strict=True):
        event = json.loads(line)
        assert set(event) == {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"}
        assert datetime.fromisoformat(event["timestamp"]).tzinfo is not None
        assert (event["endpoint"], event["model_version"], event["prediction"]) == result
        assert 0 <= event["confidence"] <= 1 and event["latency_ms"] > 0
        times.append(event["latency_ms"])
    assert times == metrics["latency_ms"]
    percentiles = np.percentile(times, [50, 95, 99])
    independent = quantiles(times, n=100, method="inclusive")
    np.testing.assert_allclose(percentiles, [independent[i] for i in (49, 94, 98)])
    print(f"Requests={len(lines)} (80 ETA, 120 cancel), successes={metrics['predictions']}, errors={metrics['errors']}")
    print(f"Last 100 cancellation flags={sum(flags[-100:])}, gauge={metrics['flag_rate']:.2%}")
    print("Latency ms: P50={:.4f}, P95={:.4f}, P99={:.4f}".format(*percentiles))
    print("PASS: drift, metrics and log checks. First 20 records:")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    test = pd.read_csv("data/test.csv")
    check_drift(pd.read_csv("data/train.csv"), test)
    check_metrics(test)
