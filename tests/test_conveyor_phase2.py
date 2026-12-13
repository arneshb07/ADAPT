import cv2
import numpy as np
import pytest
from simulation.virtual_cell import VirtualCell
from simulation.conveyor_runner import ConveyorRunner
from simulation.conveyor_view import conveyor_html

class Stub:
    def __init__(self, score): self.score = score
    def predict_image(self, image):
        return {'anomaly_score':self.score,'anomaly_map':np.zeros(image.shape[:2],dtype=np.uint8)}

@pytest.fixture
def part(tmp_path):
    image=np.zeros((100,100,3),dtype=np.uint8)
    cv2.circle(image,(50,50),30,(180,180,180),-1)
    p=tmp_path/'part.png'
    assert cv2.imwrite(str(p),image)
    return p

def test_pause_and_resume(part):
    r=ConveyorRunner(VirtualCell(part,[part]))
    r.tick(); assert r.cell.state=='READY'
    r.start();r.tick(); assert r.cell.state=='TRIGGERED'
    r.pause();r.tick(); assert r.cell.state=='TRIGGERED'
    r.start();r.tick();assert r.cell.state=='CAPTURED'
    r.tick(Stub(.8));r.tick();r.tick()
    assert not r.running and r.cell.state=='COMPLETE'
    assert r.last_result.decision=='REVIEW'
    assert r.cell.records[0]['virtual_route']=='Manual review hold'
    r.start();r.tick();assert len(r.cell.records)==1

def test_two_parts(part):
    r=ConveyorRunner(VirtualCell(part,[part,part]))
    r.start()
    for _ in range(10):r.tick(Stub(.1))
    assert r.cell.state=='COMPLETE' and not r.running
    assert [row['part'] for row in r.cell.records]==[1,2]
    assert all(row['decision']=='PASS' for row in r.cell.records)
    assert r.last_sample is not None

def test_missing_detector_blocks_inspection(part):
    r=ConveyorRunner(VirtualCell(part,[part]))
    r.advance();r.advance()
    with pytest.raises(RuntimeError):r.advance()
    assert r.cell.state=='CAPTURED'

def test_render_routes():
    assert 'L 830 135' in conveyor_html('ROUTED','PASS')
    assert 'L 830 225' in conveyor_html('ROUTED','REVIEW')
    assert 'L 830 315' in conveyor_html('ROUTED','FAIL')
    assert '<animateMotion' not in conveyor_html('COMPLETE')
    assert 'SENSOR ON' in conveyor_html('TRIGGERED')
