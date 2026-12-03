"""Models by alias from the MLflow registry, reloaded when an alias moves."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from rtml.config import MLFLOW_TRACKING_URI, MODEL_NAME
from rtml.features.defs import model_matrix, request_row

log = logging.getLogger(__name__)

# MlflowException.error_code is the name of the code. An alias that was never set, or was
# removed (the demo removes "challenger" when it promotes), is RESOURCE_DOES_NOT_EXIST on some
# MLflow versions and, on the 3.x server, INVALID_PARAMETER_VALUE with "alias ... not found".
# An unreachable server, a timeout or a 5xx is something else.
ALIAS_MISSING = "RESOURCE_DOES_NOT_EXIST"


def alias_missing(e: Exception) -> bool:
    """True when the registry answered that the alias does not exist (not that it is down)."""
    code = getattr(e, "error_code", None)
    if code == ALIAS_MISSING:
        return True
    msg = str(e).lower()
    return code == "INVALID_PARAMETER_VALUE" and "alias" in msg and "not found" in msg


@dataclass(frozen=True)
class Model:
    alias: str
    version: str
    spec: str
    booster: lgb.Booster
    features: list[str]
    threshold: float

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Batch scoring (the monitor's reference window)."""
        return np.asarray(self.booster.predict(model_matrix(frame, self.features), num_threads=1), dtype=np.float64)

    def score_one(self, rec: Mapping[str, Any]) -> float:
        """One transaction on the request path. One LightGBM thread: OpenMP threads per
        request oversubscribe the CPU as soon as requests overlap."""
        return float(self.booster.predict(request_row(rec, self.features), num_threads=1)[0])


def load(alias: str, tracking_uri: str = MLFLOW_TRACKING_URI, name: str = MODEL_NAME) -> Model | None:
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    mlflow.set_tracking_uri(tracking_uri)
    try:
        mv = MlflowClient().get_model_version_by_alias(name, alias)
    except MlflowException as e:
        if not alias_missing(e):
            raise  # the registry is not answering: that is not "no such alias"
        return None
    booster = mlflow.lightgbm.load_model(f"models:/{name}/{mv.version}")
    return Model(
        alias=alias,
        version=str(mv.version),
        spec=mv.tags.get("spec", ""),
        booster=booster,
        features=json.loads(mv.tags["features"]),
        threshold=float(mv.tags["threshold"]),
    )


class Registry:
    """Holds the champion and the challenger; a background thread follows alias moves."""

    def __init__(self, tracking_uri: str = MLFLOW_TRACKING_URI, poll_s: float = 10.0) -> None:
        self.tracking_uri = tracking_uri
        self.poll_s = poll_s
        self.models: dict[str, Model | None] = {"champion": None, "challenger": None}
        self._stop = threading.Event()

    def refresh(self) -> None:
        from mlflow import MlflowClient
        from mlflow.exceptions import MlflowException

        client = MlflowClient(self.tracking_uri)
        for alias in self.models:
            try:
                version = str(client.get_model_version_by_alias(MODEL_NAME, alias).version)
            except MlflowException as e:
                if not alias_missing(e):
                    raise  # MLflow is unreachable, not the alias gone: keep serving the model we have
                self.models[alias] = None
                continue
            current = self.models[alias]
            if current is None or current.version != version:
                self.models[alias] = load(alias, self.tracking_uri)
                log.info("loaded %s = version %s", alias, version)

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.wait(self.poll_s):
                try:
                    self.refresh()
                except Exception:  # keep serving the models we have
                    log.exception("model refresh failed")

        threading.Thread(target=loop, daemon=True, name="model-refresh").start()

    def stop(self) -> None:
        self._stop.set()

    def wait_ready(self, timeout_s: float = 120.0) -> None:
        deadline = time.monotonic() + timeout_s
        while self.models["champion"] is None and time.monotonic() < deadline:
            try:
                self.refresh()
            except Exception:
                log.warning("registry not ready yet")
            if self.models["champion"] is None:
                time.sleep(2)
