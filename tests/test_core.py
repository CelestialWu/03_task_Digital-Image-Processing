import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pytest
from src.metrics import image_metrics,saturation_overlap,partial_area,histogram_curve
from src.traditional import extract
from src.deep import nearest_map,coreset

def test_missing_object_saturation():
    assert saturation_overlap(20,20)==1
    assert saturation_overlap(50,20)==1
    assert saturation_overlap(10,20)==.5
    with pytest.raises(ValueError):saturation_overlap(1,0)

def test_image_threshold_is_strict_and_fixed():
    m=image_metrics([0,0,1,1],[0,1,2,3],1)
    assert m['auroc']==1 and m['f1']==1 and m['fp']==0
    m=image_metrics([0,1],[1,1],1)
    assert m['auroc']==.5 and m['tp']==0

def test_histogram_and_partial_area():
    assert histogram_curve(np.array([0,0,10]),np.array([10,0,0]))['pixel_auroc']==1
    assert partial_area([0,0,.1,1],[0,1,1,1],.05)==pytest.approx(1)

def test_empty_components_and_no_invented_count():
    obs=extract(np.zeros((256,512,3),np.uint8))
    assert obs['features'][0]==0 and obs['features'][1]==0
    assert obs['features'][8]==-1 and not obs['components']

def test_coreset_and_feature_coordinates():
    x=np.random.default_rng(42).normal(size=(2,3,4,32)).astype('float32')
    x/=np.linalg.norm(x,axis=-1,keepdims=True)
    memory=coreset(x,8,42)
    assert memory.shape==(8,32)
    np.testing.assert_allclose(memory,coreset(x,8,42))
    f=memory[:6].reshape(2,3,32);result=nearest_map(f,memory)
    assert result.shape==(2,3) and result.max()<.001
