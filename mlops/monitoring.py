"""Per-process prediction metrics and an allowlisted append-only audit log."""

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock

import numpy as np


LOG = Path(__file__).resolve().parents[1] / "logs" / "predictions.jsonl"


def eta_confidence(order, pipeline):
    """Input typicality using three training-fitted scales, not an error probability."""
    scaler = pipeline.named_steps["preprocess"].named_transformers_["numeric"]["scale"]
    fields = ["items", "distance_km", "order_value_inr"]
    columns = pipeline.named_steps["preprocess"].transformers_[0][2]
    indices = [columns.index(field) for field in fields]
    values = np.array([getattr(order, field) for field in fields])
    z = (values - scaler.mean_[indices]) / scaler.scale_[indices]
    return float(1 / (1 + np.sqrt(np.mean(z ** 2))))


class Monitor:
    def __init__(self, path=LOG):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.predictions = self.errors = 0
        self.flags = deque(maxlen=100)
        self.latencies = deque(maxlen=10000)

    def record(self, endpoint, version, prediction, confidence, latency_ms):
        with self.lock:
            entry = dict(timestamp=datetime.now(timezone.utc).isoformat(),
                         model_version=version, endpoint=endpoint, prediction=prediction,
                         confidence=confidence, latency_ms=latency_ms)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
            self.latencies.append(latency_ms)
            if prediction is None:
                self.errors += 1
            else:
                self.predictions += 1
                if endpoint == "/predict/cancel-risk":
                    self.flags.append(prediction)

    def snapshot(self):
        with self.lock:
            return dict(predictions=self.predictions, errors=self.errors,
                        flag_rate=sum(self.flags) / len(self.flags) if self.flags else None,
                        latency_ms=list(self.latencies))
