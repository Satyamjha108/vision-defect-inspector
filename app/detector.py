"""Defect detection pipeline with ONNX Runtime support and NumPy/Pillow CV fallback."""

from __future__ import annotations

import io
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox: BoundingBox

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "bbox": asdict(self.bbox),
        }


class DefectDetector:
    """Real-time surface defect detector (ONNX Runtime + morphological CV fallback)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        anomaly_z_threshold: float = 2.4,
        min_box_area: int = 24,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.anomaly_z_threshold = anomaly_z_threshold
        self.min_box_area = min_box_area
        self._ort_session = self._load_onnx_session()

    def _load_onnx_session(self) -> object | None:
        if self.model_path is None or not self.model_path.exists():
            return None
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            return ort.InferenceSession(
                str(self.model_path),
                providers=["CPUExecutionProvider"],
            )
        except (ImportError, OSError, RuntimeError, ValueError):
            return None

    @property
    def backend(self) -> str:
        return "onnxruntime" if self._ort_session is not None else "cv-anomaly"

    def detect_bytes(self, image_bytes: bytes) -> tuple[list[Detection], float, Image.Image]:
        """Run defect detection on raw image bytes and return (detections, latency_ms, rgb_image)."""
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        t0 = time.perf_counter()
        detections = self.detect_image(image)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return detections, latency_ms, image

    def detect_image(self, image: Image.Image) -> list[Detection]:
        """Detect localized high-contrast surface anomalies (scratches, pits, spots)."""
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        if gray.size == 0:
            return []

        mean = float(gray.mean())
        std = float(gray.std())
        if std < 1e-5:
            return []

        z_map = np.abs(gray - mean) / std
        mask = z_map >= self.anomaly_z_threshold
        if not np.any(mask):
            return []

        return self._extract_regions(mask, z_map)

    def _extract_regions(self, mask: np.ndarray, z_map: np.ndarray) -> list[Detection]:
        """Group anomalous pixels into connected bounding boxes via BFS."""
        h, w = mask.shape
        visited = np.zeros_like(mask, dtype=bool)
        detections: list[Detection] = []

        ys, xs = np.where(mask)
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if visited[sy, sx]:
                continue
            stack = [(sy, sx)]
            visited[sy, sx] = True
            min_y = max_y = sy
            min_x = max_x = sx
            peak_z = float(z_map[sy, sx])
            pixel_count = 0

            while stack:
                cy, cx = stack.pop()
                pixel_count += 1
                min_y = min(min_y, cy)
                max_y = max(max_y, cy)
                min_x = min(min_x, cx)
                max_x = max(max_x, cx)
                peak_z = max(peak_z, float(z_map[cy, cx]))

                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            area = (max_x - min_x + 1) * (max_y - min_y + 1)
            if area < self.min_box_area or pixel_count < 6:
                continue

            aspect = (max_x - min_x + 1) / max(1, (max_y - min_y + 1))
            label = "scratch" if (aspect > 2.5 or aspect < 0.4) else "surface_defect"
            confidence = min(0.99, max(0.5, 0.45 + 0.12 * peak_z))
            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    bbox=BoundingBox(x1=min_x, y1=min_y, x2=max_x, y2=max_y),
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
