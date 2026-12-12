"""Reproducible benchmark runner for Vision Defect Inspector."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.detector import DefectDetector


def _make_sample(defective: bool) -> Image.Image:
    arr = np.full((128, 128, 3), 128, dtype=np.uint8)
    if defective:
        arr[40:60, 40:80] = 250
    return Image.fromarray(arr, mode="RGB")


def main() -> None:
    detector = DefectDetector()
    samples = [(_make_sample(i % 2 == 0), i % 2 == 0) for i in range(20)]

    tracemalloc.start()
    latencies: list[float] = []
    correct = 0
    for img, expected_defect in samples:
        t0 = time.perf_counter()
        detections = detector.detect_image(img)
        latencies.append((time.perf_counter() - t0) * 1000)
        if bool(detections) == expected_defect:
            correct += 1
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    latencies_sorted = sorted(latencies)
    p95 = latencies_sorted[int(0.95 * (len(latencies_sorted) - 1))]
    payload = {
        "samples": len(samples),
        "accuracy_pct": round(100.0 * correct / len(samples), 2),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
        "p95_latency_ms": round(p95, 3),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 3),
    }

    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
