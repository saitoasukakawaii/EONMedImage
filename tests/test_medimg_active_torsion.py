import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_torsion_audit import rigid_projection


def test_exact_rigid_translation_rotation_and_radial_null():
    theta=np.arange(8)*np.pi/4
    p=np.vstack([np.column_stack((np.full(8,x),.023*np.cos(theta),.023*np.sin(theta))) for x in (0.,.02,.04)])
    q=p-p.mean(0);omega=np.array([.003,-.002,.001]);t=np.array([1e-6,-2e-6,3e-6])
    d=t+np.cross(omega,q)
    radial=q.copy();radial[:,0]=0.;radial*=2e-5
    fit=rigid_projection(p,np.stack([d,radial]))
    np.testing.assert_allclose(fit['translation_m'][0],t,rtol=0,atol=1e-16)
    np.testing.assert_allclose(fit['rotation_rad'][0],omega,rtol=0,atol=1e-14)
    assert fit['nonrigid_rms_m'][0]<1e-16
    assert fit['rigid_norm_fraction'][0]==pytest.approx(1.)
    np.testing.assert_allclose(fit['rotation_rad'][1],0.,atol=1e-15)
    assert fit['rigid_norm_fraction'][1]<1e-12
    assert fit['nonrigid_rms_m'][1]>1e-8


def test_rank_deficient_and_nonfinite_rejected():
    p=np.column_stack((np.arange(4),np.zeros(4),np.zeros(4)))
    with pytest.raises(ValueError,match='rank-deficient'):rigid_projection(p,np.zeros_like(p))
    with pytest.raises(ValueError,match='finite'):rigid_projection(p,np.full_like(p,np.nan,dtype=float))
