"""Phase 9 tests. Run: pytest -q  (the API test needs a trained model)"""
import io

import pytest
from PIL import Image

import config
from phase3_data import build_transform, crop_to_head


def test_crop_removes_black_border():
    image = Image.new("RGB", (100, 100))
    image.paste((200, 200, 200), (20, 30, 60, 80))
    assert crop_to_head(image).size == (40, 50)


def test_blank_image_is_left_alone():
    assert crop_to_head(Image.new("RGB", (50, 40))).size == (50, 40)


def test_transform_shape():
    x = build_transform()(Image.new("RGB", (300, 200)))
    assert tuple(x.shape) == (3, config.IMG_SIZE, config.IMG_SIZE)


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="train the model first")
def test_api():
    from fastapi.testclient import TestClient
    from phase8_app import app

    client = TestClient(app)
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (90, 90, 90)).save(buffer, format="PNG")
    body = client.post("/explain", files={"file": ("a.png", buffer.getvalue())}).json()
    assert set(body["scores"]) == set(config.CLASSES)
    assert sum(body["scores"].values()) == pytest.approx(1, abs=1e-4)
    assert client.post("/predict", files={"file": ("a.txt", b"x")}).status_code == 400
