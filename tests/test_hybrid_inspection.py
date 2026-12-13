import numpy as np
import cv2
import pytest
from hybrid_inspection import fusion,screen,decode_upload,validate_image

T={'ai_score':.6,'shape_score':.25,'color_score':.4,'joint':1.03}
GOOD={'ai_score':.5,'shape_score':.2,'color_score':.3}

def test_pass(): assert screen(GOOD,T)[1:3]==('PASS','PASS')
def test_geometry_review(): assert screen(dict(GOOD,shape_score=.3),T)[1:3]==('REVIEW','REVIEW')
def test_missing_review(): assert screen(dict(GOOD,color_score=None),T)[1:3]==('REVIEW','REVIEW')
def test_external_hold(): assert screen(GOOD,T,external=True)[1:3]==('PASS','REVIEW')
def test_nonfinite(): assert fusion(dict(GOOD,ai_score=np.nan),T) is None
def test_exact_cutoff(): assert screen(GOOD,dict(T,joint=fusion(GOOD,T)))[2]=='REVIEW'
def test_decode():
    im=np.zeros((80,80,3),np.uint8); ok,buf=cv2.imencode('.png',im)
    assert ok and np.array_equal(decode_upload(buf.tobytes()),im)
    with pytest.raises(ValueError): decode_upload(b'not an image')
