"""Fixtures compartidas: una mini-guía con el esquema real de MyFixit + imágenes dummy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Asegura que la raíz del proyecto esté en sys.path (para `import config` / paquete).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Una guía con el esquema EXACTO de MyFixit (subset de campos relevantes).
SAMPLE_GUIDE = {
    "Title": "MacBook Unibody A1278 Battery Replacement",
    "Ancestors": ["MacBook", "Mac Laptop", "Mac", "Root"],
    "Guidid": 816,
    "Category": "MacBook Unibody Model A1278",
    "Url": "https://www.ifixit.com/Guide/.../816",
    "Toolbox": [
        {"Name": "spudger", "Url": "http://x"},
        {"Name": ["phillips 00 screwdriver"], "Url": "http://y"},
    ],
    "Steps": [
        {
            "Order": 1,
            "Text_raw": "Grab the white plastic tab and pull the battery up and out.",
            "Lines": [{"Text": "Grab the white plastic tab and pull the battery up and out."}],
            "Images": ["http://img/one.standard"],
            "Word_level_parts_clean": ["battery"],
        },
        {
            "Order": 2,
            "Text_raw": "",  # sin Text_raw -> debe caer a Lines
            "Lines": [{"Text": "Remove the two Phillips screws"}, {"Text": "near the hinge."}],
            "Images": [],  # sin imagen
        },
    ],
}


@pytest.fixture
def sample_guide():
    return json.loads(json.dumps(SAMPLE_GUIDE))  # copia profunda


@pytest.fixture
def sample_jsonl(tmp_path, sample_guide):
    """Archivo JSONL con dos guías (segunda de otra categoría para probar el filtro)."""
    other = json.loads(json.dumps(sample_guide))
    other["Guidid"] = 999
    other["Ancestors"] = ["iPhone", "Phone", "Root"]
    p = tmp_path / "Mac.json"
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(sample_guide) + "\n")
        fh.write(json.dumps(other) + "\n")
    return p


@pytest.fixture
def dummy_image(tmp_path):
    """Crea una imagen JPEG pequeña real (para tests que abren imágenes)."""
    pytest.importorskip("PIL")
    from PIL import Image

    p = tmp_path / "dummy.jpg"
    Image.new("RGB", (32, 32), (120, 160, 200)).save(p)
    return str(p)
