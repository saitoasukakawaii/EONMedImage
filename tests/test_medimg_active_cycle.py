import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_cycle_audit import activation,phase_comparison,channel_floor


def test_native_cosine_reference():
    assert activation(0.,.8,.1,.15,.2)==0.
    assert activation(.25,.8,.1,.15,.2)==pytest.approx(1.)
    assert activation(.45,.8,.1,.15,.2)==pytest.approx(0.)
    assert activation(1.05,.8,.1,.15,.2)==pytest.approx(1.)


def test_full_state_gate_detects_hidden_motion():
    channels=['junction.p.0','0d.v.2','1d.b0001.area.0','3d.node.1.physical.4']
    a=np.array([[.5,1e-5,.001,0.],[.7,1e-5,.001,0.]])
    v=np.vstack([a,a,a])
    assert phase_comparison(v,channels,2,.001,2)['converged']
    v[-1,-1]=1e-6
    r=phase_comparison(v,channels,2,.001,2)
    assert not r['converged'] and r['comparisons'][-1]['worst_channel']==channels[-1]
    with pytest.raises(ValueError,match='complete'):phase_comparison(v[:-1],channels,2,.001,2)
    with pytest.raises(ValueError,match='unknown'):channel_floor('unknown')


def test_native_channel_scales():
    assert channel_floor('3d.node.1.physical.3')==.01
    assert channel_floor('3d.node.1.physical.4')==1e-8
    assert channel_floor('3d.node.1.physical.7')==1e-5
    assert channel_floor('3d.node.1.solid_d.2')==1e-8
