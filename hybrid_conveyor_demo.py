"""ADAPT integrated software-in-the-loop demonstrator, with actual hybrid inference."""
import time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from accuracy_audit import DATA, images, digest
from hybrid_inspection import build, BRANCHES, decode_upload
from simulation.hybrid_cell import HybridCell, ReplayItem
from simulation.safety_runner import SafetyRunner
from simulation.safety_view import safety_html

st.set_page_config(page_title='ADAPT | Hybrid Virtual Cell', layout='wide')
st.title('ADAPT | Hybrid Virtual Inspection Cell')

# Separate presentation view; no hardware or inference changes.
page = st.radio('Dashboard view', ['Live inspection', 'Hardware architecture'],
                horizontal=True, key='adapt_demo_view', label_visibility='collapsed')
if page == 'Hardware architecture':
    previous_runner = st.session_state.get('hc_runner')
    if previous_runner is not None and previous_runner.running:
        previous_runner.pause()
    st.subheader('Proposed hardware architecture | Raspberry Pi 5')
    st.caption('Design only — physical wiring and Raspberry Pi deployment not validated. Opening this view pauses virtual replay; return to Live inspection and explicitly resume.')
    diagram = Path(__file__).resolve().parent / 'assets' / 'adapt_hardware_architecture.png'
    if diagram.is_file():
        st.image(str(diagram))
        st.download_button('Download hardware diagram (PNG)', diagram.read_bytes(),
                           'ADAPT_Hardware_Architecture.png', 'image/png')
    else:
        st.error('Diagram missing. Extract the assets folder alongside this Python file.')
    st.caption('Selected: Raspberry Pi 5 and Raspberry Pi camera. Other hardware ratings and final pin assignments are pending. See official Raspberry Pi camera and GPIO documentation for interface requirements.')
    st.markdown('[Camera documentation](https://www.raspberrypi.com/documentation/accessories/camera.html) · [Raspberry Pi hardware documentation](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html)')
    st.stop()

st.warning('Software-in-the-loop demonstration. Real image inference, simulated sensing and routing. PASS is development screening only. External images always go to REVIEW. No physical validation.')

@st.cache_resource
def load_engine():
    return build(DATA)

if not (DATA/'test').is_dir() or not (DATA/'train'/'good').is_dir():
    st.error(f'Dataset missing: {DATA}'); st.stop()
runner=st.session_state.get('hc_runner')
locked=bool(runner and (runner.running or runner.fault))
with st.sidebar:
    st.header('Model and batch')
    if st.button('Fit / calibrate model', disabled=locked or st.session_state.get('hc_ready',False)):
        st.session_state.hc_ready=True
if not st.session_state.get('hc_ready'):
    st.info('Fit / calibrate the model in the sidebar before initializing a batch.'); st.stop()
try:
    with st.spinner('Loading calibrated hybrid model...'):
        engine,hashes=load_engine()
except Exception as exc:
    st.session_state.hc_ready=False; st.error(f'Model unavailable: {exc}'); st.stop()
with st.sidebar:
    st.caption(f'{engine.fit_count} fit / {engine.calibration_count} calibration images')
    mode=st.radio('Image source',['Dataset development replay','External image uploads'],disabled=locked)
    groups=[]; uploads=[]
    if mode.startswith('Dataset'):
        dirs=[p for p in sorted((DATA/'test').iterdir()) if p.is_dir() and images(p)]
        cats=st.multiselect('Replay categories',[p.name for p in dirs],default=[p.name for p in dirs],disabled=locked)
        per_class=st.slider('Images per category',1,25,5,disabled=locked)
    else:
        st.caption('Same nut type, top-down, dark background. Maximum 25 images per batch, each ≤20 MB; all route to manual review.')
        uploads=st.file_uploader('Upload components',type=['png','jpg','jpeg','bmp'],accept_multiple_files=True,disabled=locked)
    alignment=st.checkbox('Optional alignment evidence',value=False,disabled=locked)
    delay=st.slider('Virtual event interval (seconds)',0.5,2.0,0.8,0.1)
    if st.button('Initialize / reset batch',type='primary',disabled=locked):
        try:
            if mode.startswith('Dataset'):
                groups=[[ReplayItem(p.relative_to(DATA).as_posix(),path=p) for p in images(d) if digest(p) not in hashes][:per_class] for d in dirs if d.name in cats]
                queue=[g[i] for i in range(per_class) for g in groups if i<len(g)]
            else:
                if len(uploads)>25 or sum(u.size for u in uploads)>100*1024*1024: raise ValueError('Use at most 25 images and 100 MB total per batch')
                queue=[]
                for i,u in enumerate(uploads,1):
                    payload=u.getvalue(); decode_upload(payload)
                    queue.append(ReplayItem(f'external/{i:02d}_{Path(u.name).name}',payload=payload))
            if not queue: raise ValueError('Select at least one eligible image')
            st.session_state.hc_runner=SafetyRunner(HybridCell(queue))
            st.session_state.hc_alignment=alignment
            st.session_state.pop('hc_error',None)
        except Exception as exc:
            st.error(f'Batch not changed: {exc}')
    st.caption('Batch settings are applied on initialization. Interval is virtual, not belt speed.')
runner=st.session_state.get('hc_runner')
if runner is None: st.info('Initialize a batch in the sidebar.'); st.stop()
cell=runner.cell
active=cell.state!='COMPLETE'

def advance(auto=False):
    try:
        fn=runner.tick if auto else runner.advance
        fn(engine,alignment=st.session_state.hc_alignment)
        st.session_state.pop('hc_error',None)
    except Exception as exc:
        runner.pause(); st.session_state.hc_error=str(exc)

st.subheader('Virtual safety controls')
st.caption('Stops take effect at software event boundaries; no physical emergency-stop functionality.')
a,b,c,d=st.columns(4)
a.button('Virtual stop',on_click=runner.trip,disabled=not active or bool(runner.fault),type='primary')
b.button('Inject conveyor jam',on_click=runner.trip,args=('CONVEYOR_JAM',),disabled=not active or bool(runner.fault))
c.button('Arm camera fault',on_click=runner.arm_camera_fault,disabled=bool(runner.fault) or runner.camera_fault_armed or cell.state not in {'READY','TRIGGERED'})
d.button('Reset interlock',on_click=runner.reset_interlock,disabled=not bool(runner.fault))
if runner.fault: st.error(f'VIRTUAL INTERLOCK: {runner.fault}. Reset then explicitly restart.')
elif runner.camera_fault_armed: st.warning('Camera fault armed for next capture.')
a,b,c=st.columns(3)
a.button('Start / resume automatic replay',on_click=runner.start,disabled=runner.running or not active or bool(runner.fault),type='primary')
b.button('Pause after current event',on_click=runner.pause,disabled=not runner.running)
manual=c.button('Advance one event',disabled=runner.running or not active or bool(runner.fault))
if manual: advance()
if st.session_state.get('hc_error'): st.error(st.session_state.hc_error)
status='INTERLOCKED' if runner.fault else 'COMPLETE' if not active else 'RUNNING' if runner.running else 'PAUSED / MANUAL'
st.write(f'**{status}** | {cell.state} | Part {min(cell.index+1,len(cell.queue))}/{len(cell.queue)}')
components.html(safety_html(cell.state,(cell.result or {}).get('decision'),duration=delay*.75,fault=runner.fault,paused=not runner.running and not manual,part=min(cell.index+1,len(cell.queue)),total=len(cell.queue)),height=380,scrolling=False)
if cell.current_item: st.caption('Current input: '+cell.current_item.label)
counts=Counter(r['decision'] for r in cell.records)
for col,name,value in zip(st.columns(3),['Routed','Development PASS','REVIEW'],[len(cell.records),counts['PASS'],counts['REVIEW']]): col.metric(name,value)
if runner.last_result is not None:
    r=runner.last_result
    st.subheader('Latest actual inspection'); st.caption(str(runner.last_path))
    a,b,c=st.columns(3)
    a.metric('Disposition',r['decision']); b.metric('Joint evidence ratio','Unavailable' if r.get('joint_score') is None else f"{r['joint_score']:.4f}")
    c.metric('Inspection time','Unavailable' if r.get('inspection_ms') is None else f"{r['inspection_ms']:.1f} ms")
    st.write(r['reason']); st.caption('Candidate signal: '+str(r.get('candidate_decision','Unavailable'))+' | Not production acceptance')
    for col,k in zip(st.columns(3),BRANCHES):
        v=r.get(k); col.metric(k.replace('_',' ').title(),'Unavailable' if v is None else f'{v:.4f}'); col.caption(f"Calibration cutoff: {engine.thresholds[k]:.4f}")
    st.caption(f"Joint cutoff: {engine.thresholds['joint']:.4f}. Ratio is not a probability.")
    a,b,c=st.columns(3)
    if runner.last_sample is not None: a.image(runner.last_sample,channels='BGR',caption='Captured input')
    if r.get('overlay') is not None: b.image(r['overlay'],channels='BGR',caption='Calibrated candidate overlay (not confirmed defects)')
    if r.get('defect_mask') is not None: c.image(r['defect_mask'].astype(np.uint8)*255,caption='Candidate pixel mask')
    if r.get('aligned') is not None:
        st.image(r['aligned'],channels='BGR',caption='Optional aligned input',width=300); st.caption(f"Silhouette IoU: {r['alignment_iou']:.3f}; surface ratio: {r['surface_score']:.3f}. Diagnostic only.")
    for err in r.get('errors',[]): st.warning(err)
if cell.records:
    st.subheader('Session results — simulation only'); df=pd.DataFrame(cell.records); st.dataframe(df)
    st.download_button('Export simulation session CSV',df.to_csv(index=False).encode('utf-8'),'adapt_hybrid_conveyor_session.csv','text/csv',disabled=runner.running)
st.subheader('Virtual event log'); st.code('\n'.join(cell.events[-20:]) or 'Waiting for virtual trigger.',language='text')
st.caption('FAIL is reserved. External images always require manual review; no hard-failure constraint is validated.')
if runner.running and active:
    time.sleep(delay)
    if runner.running: advance(auto=True)
    st.rerun()
