"""ADAPT Stage 3 - Phase 1. Run from the project root with Streamlit."""
from pathlib import Path
from collections import Counter

import pandas as pd
import streamlit as st

from simulation.virtual_cell import VirtualCell
from src.anomaly_model import AnomalyDetector

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'raw' / 'mvtec-ad-metal-nut' / 'metal_nut'
TRAIN = DATA / 'train' / 'good'
TEST = DATA / 'test'
EXT = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

st.set_page_config(page_title='ADAPT | Virtual Inspection Cell', layout='wide')
st.title('ADAPT | Virtual Inspection Cell')
st.caption('Stage 3 development • Phase 1 • Dataset replay / software-in-the-loop')
st.warning('Conveyor, sensor, camera and sorting are virtual. Inspection algorithms run on real dataset images. No physical hardware or production validation is claimed.')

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
    st.error('No training references or test images found.')
    st.stop()

with st.sidebar:
    st.header('Configure batch')
    ref = st.selectbox('Known-good reference', refs, format_func=lambda p: p.name)
    selected = st.multiselect('Replay categories', [p.name for p in categories],
                              default=[p.name for p in categories])
    per_class = st.slider('Images per category', 1, 5, 1)
    pixel = st.slider('Surface threshold', 5, 100, 25)
    area = st.slider('Minimum candidate area', 5, 1000, 100, step=5)
    threshold = st.number_input('Anomaly review threshold (demo only)', 0.0, 10.0, 0.30, 0.01)
    if st.button('Initialize / reset batch', type='primary'):
        # Deterministic round-robin replay; labels select inputs, never decisions.
        groups = [images(p)[:per_class] for p in categories if p.name in selected]
        queue = [g[i] for i in range(per_class) for g in groups if i < len(g)]
        st.session_state.cell = VirtualCell(ref, queue)
        st.session_state.settings = dict(pixel_threshold=pixel, min_component_area=area,
                                         anomaly_threshold=threshold)
    st.caption('Settings take effect when the batch is initialized.')

if 'cell' not in st.session_state:
    st.info('Choose replay categories and initialize a batch in the sidebar.')
    st.stop()
cell = st.session_state.cell
if not cell.queue:
    st.warning('Select at least one category and initialize the batch again.')
    st.stop()

labels = {'READY':'Trigger sensor', 'TRIGGERED':'Capture dataset image',
          'CAPTURED':'Run actual inspection', 'INSPECTED':'Route virtually',
          'ROUTED':'Advance to next part', 'COMPLETE':'Batch complete'}
if st.button(labels[cell.state], disabled=cell.state == 'COMPLETE', type='primary'):
    detector = None
    if cell.state == 'CAPTURED':
        try:
            with st.spinner('Loading / using normal-image feature bank...'):
                detector, count = load_detector(str(TRAIN))
            st.session_state.training_count = count
        except Exception as exc:
            st.error(f'Model initialization failed: {exc}. Inspection is blocked; retry after fixing it.')
            st.stop()
    cell.advance(detector, **st.session_state.settings)

st.subheader('Virtual station sequence')
steps = [('READY', '1 • Infeed'), ('TRIGGERED', '2 • Sensor'), ('CAPTURED', '3 • Camera'),
         ('INSPECTED', '4 • AI inspection'), ('ROUTED', '5 • Sorting')]
for col, (state, name) in zip(st.columns(5), steps):
    col.write(name)
    col.write('**ACTIVE**' if cell.state == state else '—')
st.write(f'Controller state: **{cell.state}** | Part {min(cell.index + 1, len(cell.queue))}/{len(cell.queue)}')
if 'training_count' in st.session_state:
    st.caption(f"Normal images fitted: {st.session_state.training_count}")
if cell.current_path:
    st.caption('Input: ' + cell.current_path.parent.name + '/' + cell.current_path.name)

counts = Counter(row['decision'] for row in cell.records)
for col, name, value in zip(st.columns(4), ['Routed', 'PASS', 'REVIEW', 'FAIL'],
                            [len(cell.records), counts['PASS'], counts['REVIEW'], counts['FAIL']]):
    col.metric(name, value)
if cell.sample is not None:
    st.image(cell.sample, channels='BGR', caption='Captured dataset image', width=300)
if cell.result is not None:
    r = cell.result
    st.subheader(f'Actual inspection: {r.decision}')
    st.write(r.reason)
    st.write(f'Inspection time: {r.elapsed_ms:.1f} ms (excludes model initialization, capture and virtual routing)')
    if r.anomaly_score is not None:
        st.metric('Feature-distance score', f'{r.anomaly_score:.4f}')
    c1, c2 = st.columns(2)
    if r.surface is not None and r.surface.valid:
        c1.image(r.surface.annotated_image, channels='BGR', caption='Candidate differences (not confirmed defects)')
    if r.anomaly_map is not None:
        import cv2
        c2.image(cv2.applyColorMap(r.anomaly_map, cv2.COLORMAP_JET), channels='BGR',
                 caption='Relative anomaly map (not thermal data)')
if cell.records:
    st.subheader('Session results — simulation only')
    df = pd.DataFrame(cell.records)
    st.dataframe(df)
    st.download_button('Export simulation session CSV', df.to_csv(index=False).encode('utf-8'),
                       'adapt_simulation_session.csv', 'text/csv')
st.subheader('Virtual event log')
st.code('\n'.join(cell.events[-15:]) or 'Waiting for virtual trigger.', language='text')
st.caption('Phase 1 uses manual stepping. Continuous conveyor animation, stop/recovery and physical integration are not implemented. No validated FAIL constraint is configured.')
