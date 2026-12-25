
from __future__ import annotations

import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from typing import Deque, Dict, List

import numpy as np


class FPSCounter:
    

    def __init__(self, window: int = 30):
        self._window: Deque[float] = deque(maxlen=window)
        self.history: List[float] = []
        self._last = None

    def tick(self) -> None:
        now = time.perf_counter()
        if self._last is not None:
            dt = now - self._last
            self._window.append(dt)
            self.history.append(dt)
        self._last = now

    def reset_clock(self) -> None:
        self._last = None

    @property
    def fps(self) -> float:
        if not self._window:
            return 0.0
        return 1.0 / max(np.mean(self._window), 1e-9)

    @property
    def median_fps(self) -> float:
        if not self.history:
            return 0.0
        return 1.0 / max(float(np.median(self.history)), 1e-9)


class StageTimer:
    

    def __init__(self, smoothing: float = 0.9):
        self.smoothing = smoothing
        self._smoothed: "OrderedDict[str, float]" = OrderedDict()
        self.history: Dict[str, List[float]] = {}

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - start) * 1000.0)

    def add(self, name: str, ms: float) -> None:
        self.history.setdefault(name, []).append(ms)
        if name in self._smoothed:
            a = self.smoothing
            self._smoothed[name] = a * self._smoothed[name] + (1 - a) * ms
        else:
            self._smoothed[name] = ms

    def ms(self, name: str) -> float:
        return self._smoothed.get(name, 0.0)

    def items(self):
        return self._smoothed.items()

    def summary(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for name, values in self.history.items():
            arr = np.asarray(values)
            out[name] = {
                "median_ms": round(float(np.median(arr)), 3),
                "mean_ms": round(float(arr.mean()), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "count": int(arr.size),
            }
        return out
