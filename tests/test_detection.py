import pytest
import numpy as np
from pathlib import Path
from ultralytics import YOLO


@pytest.fixture(scope="module")
def model():
    return YOLO("yolov8n.pt")


def test_model_loads(model):
    assert model is not None
    assert hasattr(model, 'predict')


def test_normal_image(model):
    results = model("test_images/normal.jpg")
    assert len(results) > 0
    assert results[0].orig_img is not None


def test_black_image(model):
    black = np.zeros((640, 640, 3), dtype=np.uint8)
    results = model(black)
    assert results is not None

def test_tiny_image(model):
    results = model("test_images/tiny.jpg")
    assert results is not None


def test_empty_file(model):
    with pytest.raises(Exception):
        results = model("test_images/empty.jpg")


def test_boxes_within_image_bounds(model):
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[140:340, 220:420] = 255
    results = model(img)
    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy
        h, w = results[0].orig_shape[:2]
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            assert 0 <= x1 <= w
            assert 0 <= y1 <= h
            assert 0 <= x2 <= w
            assert 0 <= y2 <= h
            assert x1 < x2
            assert y1 < y2


def test_confidence_range(model):
    img = np.ones((640, 640, 3), dtype=np.uint8) * 128
    results = model(img)
    if results[0].boxes is not None:
        confs = results[0].boxes.conf
        for conf in confs:
            assert 0.0 <= conf <= 1.0
