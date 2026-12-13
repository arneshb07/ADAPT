import cv2
import numpy as np
from simulation.hybrid_cell import ReplayItem, HybridCell
from simulation.safety_runner import SafetyRunner

class Stub:
    def __init__(self,decision='PASS'): self.decision=decision; self.calls=[]
    def inspect(self,im,external=False,alignment=False):
        self.calls.append((external,alignment))
        return dict(decision=self.decision,candidate_decision=self.decision,reason='stub',errors=[],ai_score=.4,shape_score=.2,color_score=.1,joint_score=.8,inspection_ms=1)

def item(tmp_path,external=False):
    ok,payload=cv2.imencode('.png',np.full((80,80,3),100,np.uint8)); assert ok
    if external: return ReplayItem('external/one.png',payload=payload.tobytes())
    p=tmp_path/'one.png'; p.write_bytes(payload.tobytes()); return ReplayItem('test/good/one.png',path=p)

def run(r,m):
    for _ in range(20):
        if r.cell.state=='COMPLETE': return
        r.advance(m)
    raise AssertionError('Did not complete')

def test_dataset_pass(tmp_path):
    m=Stub(); r=SafetyRunner(HybridCell([item(tmp_path)])); run(r,m)
    assert r.cell.records[0]['decision']=='PASS' and m.calls==[(False,False)]
    assert r.last_result['decision']=='PASS'

def test_external_always_review(tmp_path):
    m=Stub(); r=SafetyRunner(HybridCell([item(tmp_path,True)])); run(r,m)
    assert r.cell.records[0]['decision']=='REVIEW' and r.cell.records[0]['candidate_decision']=='PASS'
    assert m.calls==[(True,False)] and r.last_result['decision']=='REVIEW'

def test_two_parts_stop_before_route(tmp_path):
    m=Stub(); r=SafetyRunner(HybridCell([item(tmp_path),item(tmp_path,True)]))
    for _ in range(3): r.advance(m)
    assert r.cell.state=='INSPECTED'; r.trip(); r.advance(m); assert not r.cell.records
    r.reset_interlock(); assert not r.running; run(r,m)
    assert [v['decision'] for v in r.cell.records]==['PASS','REVIEW']
    assert len(m.calls)==2

def test_camera_retry(tmp_path):
    m=Stub(); r=SafetyRunner(HybridCell([item(tmp_path)])); r.arm_camera_fault(); r.advance(m); r.advance(m)
    assert r.fault=='CAMERA_UNAVAILABLE' and not m.calls
    r.reset_interlock(); run(r,m); assert len(r.cell.records)==1 and len(m.calls)==1

def test_engine_error_holds(tmp_path):
    class Broken:
        def inspect(self,*a,**k): raise RuntimeError('failure')
    r=SafetyRunner(HybridCell([item(tmp_path)])); run(r,Broken())
    assert r.cell.records[0]['decision']=='REVIEW' and 'failure' in r.cell.records[0]['errors']

def test_invalid_capture_interlocks():
    m=Stub(); r=SafetyRunner(HybridCell([ReplayItem('external/bad.png',payload=b'bad')]))
    r.advance(m); r.advance(m)
    assert r.fault=='CAMERA_UNAVAILABLE' and r.cell.state=='TRIGGERED' and not m.calls and not r.cell.records
