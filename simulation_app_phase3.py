"""ADAPT Phase 3: virtual fault handling and replay with actual inspection. No hardware I/O."""
from pathlib import Path
from collections import Counter
import time

import cv2
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from simulation.virtual_cell import VirtualCell
from simulation.safety_runner import SafetyRunner
from simulation.safety_view import safety_html
from src.anomaly_model import AnomalyDetector

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'raw' / 'mvtec-ad-metal-nut' / 'metal_nut'
TRAIN, TEST = DATA / 'train' / 'good', DATA / 'test'
EXT = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
st.set_page_config(page_title='ADAPT | Automated Virtual Cell', layout='wide')
st.title('ADAPT | Automated Virtual Inspection Cell')
st.caption('Stage 3 • Phase 3 • Software-in-the-loop / dataset replay')
st.warning('Virtual conveyor, sensor, camera and sorting. Actual OpenCV and ResNet18 image inference. No physical hardware or production validation.')

@st.cache_resource
def load_detector(folder):
    model = AnomalyDetector(device='cpu')
    count = model.fit(folder)
    return model, count


def images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT)


if not TRAIN.is_dir() or not TEST.is_dir():
    st.error(f'Dataset folders not found: {DATA}')
    st.stop()
refs = images(TRAIN)
categories = [p for p in sorted(TEST.iterdir()) if p.is_dir() and images(p)]
if not refs or not categories:
    st.error('No normal references or test images found.')
    st.stop()
existing = st.session_state.get('p3_runner')
locked = bool(existing and (existing.running or existing.fault))
with st.sidebar:
    st.header('Configure batch')
    ref = st.selectbox('Known-good reference', refs, format_func=lambda p:p.name, disabled=locked)
    selected = st.multiselect('Replay categories', [p.name for p in categories], default=[p.name for p in categories], disabled=locked)
    per_class = st.slider('Images per category', 1, 5, 1, disabled=locked)
    pixel = st.slider('Surface threshold', 5, 100, 25, disabled=locked)
    area = st.slider('Minimum candidate area', 5, 1000, 100, step=5, disabled=locked)
    threshold = st.number_input('Anomaly review threshold (demo only)', 0.0, 10.0, 0.30, 0.01, disabled=locked)
    delay = st.slider('Virtual event interval (seconds)', 0.5, 2.0, 0.8, 0.1)
    if st.button('Initialize / reset batch', type='primary', disabled=locked):
        groups = [images(p)[:per_class] for p in categories if p.name in selected]
        queue = [g[i] for i in range(per_class) for g in groups if i < len(g)]
        st.session_state.p3_runner = SafetyRunner(VirtualCell(ref, queue))
        st.session_state.p3_settings = dict(pixel_threshold=pixel, min_component_area=area, anomaly_threshold=threshold)
        st.session_state.pop('p3_error', None)
        st.session_state.pop('p3_count', None)
    st.caption('Batch settings apply on initialization. Virtual event interval is not physical belt speed.')

if 'p3_runner' not in st.session_state:
    st.info('Configure the batch and initialize it in the sidebar.')
    st.stop()
runner = st.session_state.p3_runner
cell = runner.cell
if not cell.queue:
    st.warning('Select at least one category and initialize again.')
    st.stop()


def advance(auto=False):
    if runner.fault:
        return False
    detector = None
    if cell.state == 'CAPTURED':
        try:
            with st.spinner('Running inspection / loading feature bank if needed...'):
                detector, count = load_detector(str(TRAIN))
            st.session_state.p3_count = count
        except Exception as exc:
            runner.pause()
            st.session_state.p3_error = f'Model initialization failed: {exc}. Fix the issue before resuming.'
            return False
    st.session_state.pop('p3_error', None)
    if auto:
        runner.tick(detector, **st.session_state.p3_settings)
    else:
        runner.advance(detector, **st.session_state.p3_settings)
    return True


def start():
    runner.start()


def pause():
    runner.pause()


st.subheader('Virtual safety controls')
st.caption('Software event-boundary interlock only. An in-progress inference or animation may finish before the stop is processed. Not a physical E-stop.')
active = cell.state != 'COMPLETE'
a,b,c,d = st.columns(4)
a.button('Virtual stop', on_click=runner.trip, disabled=not active or bool(runner.fault), type='primary')
b.button('Inject conveyor jam', on_click=runner.trip, args=('CONVEYOR_JAM',), disabled=not active or bool(runner.fault))
c.button('Arm camera fault', on_click=runner.arm_camera_fault, disabled=bool(runner.fault) or runner.camera_fault_armed or cell.state not in {'READY','TRIGGERED'})
d.button('Reset interlock', on_click=runner.reset_interlock, disabled=not bool(runner.fault))
if runner.fault:
    st.error(f'VIRTUAL INTERLOCK: {runner.fault}. Progression inhibited. Reset, then explicitly restart. Camera faults retry the same capture.')
elif runner.camera_fault_armed:
    st.warning('Injected camera fault armed for next capture.')
c1,c2,c3 = st.columns(3)
c1.button('Start / resume automatic replay', on_click=start, disabled=runner.running or not active or bool(runner.fault), type='primary')
c2.button('Pause after current event', on_click=pause, disabled=not runner.running)
manual = c3.button('Advance one event', disabled=runner.running or not active or bool(runner.fault))
if manual:
    advance()
if st.session_state.get('p3_error'):
    st.error(st.session_state.p3_error)
status = 'INTERLOCKED' if runner.fault else 'COMPLETE' if cell.state=='COMPLETE' else 'AUTO RUNNING' if runner.running else 'PAUSED / MANUAL'
st.write(f'**{status}** | Controller: {cell.state} | Part {min(cell.index+1,len(cell.queue))}/{len(cell.queue)}')
components.html(safety_html(cell.state, getattr(cell.result,'decision',None), duration=delay*0.75,
                            fault=runner.fault, paused=not runner.running and not manual,
                            part=min(cell.index+1,len(cell.queue)), total=len(cell.queue)), height=380, scrolling=False)
if cell.current_path:
    st.caption('Current input: ' + cell.current_path.parent.name + '/' + cell.current_path.name)
if 'p3_count' in st.session_state:
    st.caption(f"Normal images fitted: {st.session_state.p3_count}")
counts = Counter(r['decision'] for r in cell.records)
for col,name,value in zip(st.columns(4),['Routed','PASS','REVIEW','FAIL'],[len(cell.records),counts['PASS'],counts['REVIEW'],counts['FAIL']]):
    col.metric(name,value)
if runner.last_result is not None:
    r = runner.last_result
    st.subheader('Latest completed actual inspection')
    st.caption(runner.last_path.parent.name + '/' + runner.last_path.name)
    a,b,c=st.columns(3)
    a.metric('Decision',r.decision)
    b.metric('Anomaly score', f'{r.anomaly_score:.4f}' if r.anomaly_score is not None else 'Unavailable')
    c.metric('Inspection time',f'{r.elapsed_ms:.1f} ms')
    st.write(r.reason)
    st.caption('Time excludes model initialization, capture, animation and routing.')
    a,b,c=st.columns(3)
    if runner.last_sample is not None:
        a.image(runner.last_sample,channels='BGR',caption='Captured dataset image')
    if r.surface is not None and r.surface.valid:
        b.image(r.surface.annotated_image,channels='BGR',caption='Candidate differences (not confirmed defects)')
    if r.anomaly_map is not None:
        c.image(cv2.applyColorMap(r.anomaly_map,cv2.COLORMAP_JET),channels='BGR',caption='Relative anomaly map (not thermal data)')
if cell.records:
    st.subheader('Session results — simulation only')
    df=pd.DataFrame(cell.records)
    st.dataframe(df)
    st.download_button('Export simulation session CSV',df.to_csv(index=False).encode('utf-8'),'adapt_phase3_session.csv','text/csv',disabled=runner.running)
st.subheader('Virtual event log')
st.code('\n'.join(cell.events[-15:]) or 'Waiting for virtual trigger.',language='text')
st.caption('FAIL remains reserved; no validated hard-failure constraint is configured. Virtual interlock and fault injection are software-only. Physical integration and safety verification remain future work.')
# One event per rerun. No background thread; pause takes effect between events.
if runner.running and cell.state != 'COMPLETE':
    time.sleep(delay)
    if runner.running:
        advance(auto=True)
    st.rerun()
