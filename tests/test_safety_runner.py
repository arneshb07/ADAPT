import cv2
import numpy as np
import pytest
from simulation.virtual_cell import VirtualCell
from simulation.safety_runner import SafetyRunner
from simulation.safety_view import safety_html

class Stub:
    def predict_image(self, image):
        return {'anomaly_score': .1, 'anomaly_map': np.zeros(image.shape[:2], dtype=np.uint8)}

@pytest.fixture
def part(tmp_path):
    p = tmp_path / 'part.png'
    assert cv2.imwrite(str(p), np.full((100,100,3), 180, dtype=np.uint8))
    return p

def test_stop_blocks_every_advance(part):
    r = SafetyRunner(VirtualCell(part,[part]))
    r.start(); r.tick(); r.trip()
    r.start(); r.tick(); r.advance()
    assert not r.running and r.cell.state == 'TRIGGERED' and not r.cell.records
    r.reset_interlock(); r.tick()
    assert not r.running and r.cell.state == 'TRIGGERED'
    r.start(); r.tick(); assert r.cell.state == 'CAPTURED'

def test_jam_before_route(part):
    r = SafetyRunner(VirtualCell(part,[part]))
    r.advance(); r.advance(); r.advance(Stub()); r.trip('CONVEYOR_JAM')
    r.advance(); assert not r.cell.records and r.cell.state == 'INSPECTED'
    r.reset_interlock(); r.advance(); r.advance()
    assert len(r.cell.records) == 1 and r.cell.state == 'COMPLETE'

def test_camera_fault_retry(part):
    r = SafetyRunner(VirtualCell(part,[part]))
    r.arm_camera_fault(); r.start(); r.tick(); r.tick()
    assert r.fault == 'CAMERA_UNAVAILABLE' and r.cell.state == 'TRIGGERED'
    assert r.cell.sample is None and not r.cell.records
    r.reset_interlock(); r.start(); r.tick(); r.tick(Stub()); r.tick(); r.tick()
    assert r.cell.state == 'COMPLETE' and len(r.cell.records) == 1

def test_unreadable_image_holds(part,tmp_path):
    missing = tmp_path / 'missing.png'
    r = SafetyRunner(VirtualCell(part,[missing])); r.advance(); r.advance()
    assert r.fault == 'CAMERA_UNAVAILABLE' and r.cell.state == 'TRIGGERED'
    r.reset_interlock(); r.advance(); assert r.fault == 'CAMERA_UNAVAILABLE'
    assert not r.cell.records

def test_stop_after_route_no_duplicate(part):
    r = SafetyRunner(VirtualCell(part,[part,part])); r.start()
    for _ in range(4): r.tick(Stub())
    assert r.cell.state == 'ROUTED' and len(r.cell.records) == 1
    r.trip(); r.reset_interlock(); r.start()
    for _ in range(6): r.tick(Stub())
    assert r.cell.state == 'COMPLETE' and [x['part'] for x in r.cell.records] == [1,2]

def test_interlock_view_static():
    html = safety_html('ROUTED','REVIEW',fault='OPERATOR_STOP')
    assert '<animateMotion' not in html and 'class="belt"' not in html
    assert 'VIRTUAL INTERLOCK ACTIVE' in html and 'OPERATOR_STOP' in html
    assert 'BATCH COMPLETE' in safety_html('COMPLETE')
