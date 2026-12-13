"""Independent development dashboard; launch with streamlit run hybrid_app.py."""
import cv2
import numpy as np
import streamlit as st
from hybrid_inspection import build, decode_upload, BRANCHES
from accuracy_audit import DATA, images, read_image, digest

st.set_page_config(page_title='ADAPT | Hybrid Inspection',layout='wide')
st.title('ADAPT | Hybrid inspection')
st.warning('Development screening only. No production or physical validation. External images always require manual review.')

@st.cache_resource
def load_model():
    return build(DATA)

if 'hybrid_ready' not in st.session_state: st.session_state.hybrid_ready=False
if st.sidebar.button('Fit / calibrate model',disabled=st.session_state.hybrid_ready):
    st.session_state.hybrid_ready=True
if not st.session_state.hybrid_ready:
    st.info('Select Fit / calibrate model to fit on the normal training split and calibrate on held-out normal images.')
    st.stop()
try:
    with st.spinner('Loading calibrated hybrid model...'):
        engine,hashes=load_model()
except Exception as exc:
    st.session_state.hybrid_ready=False; st.error(str(exc)); st.stop()
st.sidebar.caption(f'{engine.fit_count} fitting / {engine.calibration_count} calibration images')
mode=st.sidebar.radio('Image source',['Dataset development image','External image upload'])
external=mode=='External image upload'
alignment=st.sidebar.checkbox('Optional reference alignment / surface score',value=False)
image=None; name=''
try:
    if external:
        st.info('Use a top-down, well-lit photograph of the same metal-nut type on a dark background. A different component needs its own calibration.')
        upload=st.file_uploader('Upload an independently captured image',type=['png','jpg','jpeg','bmp'])
        if upload is not None:
            image=decode_upload(upload.getvalue()); name=upload.name
    else:
        category=st.sidebar.selectbox('Category',[p.name for p in sorted((DATA/'test').iterdir()) if p.is_dir()])
        paths=[p for p in images(DATA/'test'/category) if digest(p) not in hashes]
        if paths:
            path=st.sidebar.selectbox('Image',paths,format_func=lambda p:p.name)
            image=read_image(path); name=f'{category}/{path.name}'
except (ValueError,OSError,cv2.error) as exc:
    st.error(f'Image unavailable: {exc}'); st.stop()
if image is None: st.stop()
# Recompute only on explicit inspection, clear stale output when settings/image change.
import hashlib
key=(external,alignment,name,hashlib.sha256(image.tobytes()).hexdigest(),image.shape)
if st.session_state.get('hybrid_key')!=key:
    st.session_state.pop('hybrid_result',None); st.session_state.hybrid_key=key
if st.button('Inspect component',type='primary'):
    try:
        with st.spinner('Inspecting...'):
            st.session_state.hybrid_result=engine.inspect(image,external=external,alignment=alignment)
    except Exception as exc:
        st.session_state.pop('hybrid_result',None); st.error(f'Inspection unavailable — REVIEW: {exc}')
r=st.session_state.get('hybrid_result')
if r is None:
    st.image(image,channels='BGR',caption=name,width=350); st.stop()
c=st.columns(3)
c[0].metric('Disposition (development)',r['decision']); c[1].metric('Joint evidence ratio','Unavailable' if r['joint_score'] is None else f"{r['joint_score']:.4f}"); c[2].metric('Inspection processing time',f"{r['inspection_ms']:.1f} ms")
st.write(r['reason'])
if external: st.write('Experimental screening signal:',r['candidate_decision'],'— not acceptance authorization')
st.caption('No FAIL outcome is configured. Joint evidence ratio is not a probability.')
cols=st.columns(3)
for col,key_,label in zip(cols,BRANCHES,['AI anomaly','Geometry','Colour']):
    v=r[key_]; col.metric(label,'Unavailable' if v is None else f'{v:.4f}'); col.caption(f"Normal calibration cutoff: {engine.thresholds[key_]:.4f}")
st.caption(f"Joint cutoff: {engine.thresholds['joint']:.4f} | Pixel cutoff: {engine.thresholds['pixel']:.4f}")
cols=st.columns(3); cols[0].image(image,channels='BGR',caption='Input',use_container_width=True)
if r['overlay'] is not None:
    cols[1].image(r['overlay'],channels='BGR',caption='Calibrated anomaly candidates (not confirmed defects)',use_container_width=True)
    cols[2].image(r['defect_mask'].astype(np.uint8)*255,caption='Candidate pixel mask',use_container_width=True)
if alignment:
    st.subheader('Optional surface evidence — does not control decision')
    if r['aligned'] is not None:
        cols=st.columns(2); cols[0].image(engine.reference,channels='BGR',caption='Known-good reference'); cols[1].image(r['aligned'],channels='BGR',caption='Aligned input')
        st.write(f"Silhouette IoU: {r['alignment_iou']:.3f} | ECC: {r['alignment_correlation']:.3f} | Surface difference ratio: {r['surface_score']:.3f}")
    else: st.warning('Optional alignment unavailable')
for e in r['errors']: st.warning(e)
