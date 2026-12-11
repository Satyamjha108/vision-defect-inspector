"""Image annotation helpers for bounding boxes and labels."""

from __future__ import annotations

import base64
import io

from PIL import Image, ImageDraw

from app.detector import Detection


def annotate_image(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Draw bounding boxes and confidence labels on a copy of the image."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for det in detections:
        b = det.bbox
        color = "#FF3B30" if det.label == "scratch" else "#FF9500"
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=2)
        tag = f"{det.label} {det.confidence:.2f}"
        text_y = max(0, b.y1 - 12)
        draw.text((b.x1 + 2, text_y), tag, fill=color)

    return annotated


def image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def image_to_base64_png(image: Image.Image) -> str:
    return base64.b64encode(image_to_png_bytes(image)).decode("ascii")
