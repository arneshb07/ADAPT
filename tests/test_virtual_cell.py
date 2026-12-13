from types import SimpleNamespace

import cv2
import numpy as np

from src.inspection_pipeline import inspect_part
from simulation.virtual_cell import VirtualCell


class FakeDetector:
    def __init__(self, score=0.1):
        self.score = score
    def predict_image(self, image):
        return {'anomaly_score': self.score, 'anomaly_map': np.zeros(image.shape[:2], dtype=np.uint8)}


def sample_image():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(img, (50, 50), 30, (180, 180, 180), -1)
    return img


def test_identical_does_not_override_anomaly():
    img = sample_image()
    assert inspect_part(img, img.copy(), FakeDetector(0.8)).decision == 'REVIEW'


def test_missing_image_requires_review():
    assert inspect_part(sample_image(), None, FakeDetector()).decision == 'REVIEW'


def test_bad_score_requires_review():
    img = sample_image()
    assert inspect_part(img, img, FakeDetector(float('nan'))).decision == 'REVIEW'


def test_model_error_requires_review():
    class BrokenDetector:
        def predict_image(self, image):
            raise RuntimeError('unavailable')
    img = sample_image()
    assert inspect_part(img, img, BrokenDetector()).decision == 'REVIEW'


def test_controller_routes_once_and_completes(tmp_path):
    path = tmp_path / 'part.png'
    assert cv2.imwrite(str(path), sample_image())
    cell = VirtualCell(path, [path])
    for expected in ['TRIGGERED', 'CAPTURED', 'INSPECTED', 'ROUTED', 'COMPLETE']:
        cell.advance(FakeDetector())
        assert cell.state == expected
    assert len(cell.records) == 1
    assert cell.records[0]['virtual_route'] == 'Accept bin'
    cell.advance(FakeDetector())
    assert len(cell.records) == 1


def test_missing_capture_routes_to_hold(tmp_path):
    path = tmp_path / 'ref.png'
    assert cv2.imwrite(str(path), sample_image())
    cell = VirtualCell(path, [tmp_path / 'missing.png'])
    for _ in range(4):
        cell.advance(FakeDetector())
    assert cell.records[0]['virtual_route'] == 'Manual review hold'
