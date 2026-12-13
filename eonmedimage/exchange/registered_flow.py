"""Explicit rigid MRI-to-mesh frame registration for conservative P1 transfer."""
import numpy as np
from ..core.image import Spatial
from ..hemodynamics.flow import FlowSeries


def transform_flow(series,source_to_target_lps_mm,*,reviewed):
    """x_target = R x_source + t (mm); velocity rotates, never translates.

    Reject reflection, scaling and shear. Registration evidence and pressure
    references are supplied by the user; this function is not registration
    estimation or clinical motion compensation.
    """
    A=np.asarray(source_to_target_lps_mm,float)
    if reviewed is not True or A.shape!=(4,4) or not np.isfinite(A).all() or not np.allclose(A[3],[0,0,0,1],atol=1e-10,rtol=0):
        raise ValueError('reviewed finite homogeneous rigid transform required')
    R=A[:3,:3]; t=A[:3,3]
    if not np.allclose(R.T@R,np.eye(3),atol=1e-8,rtol=0) or not np.isclose(np.linalg.det(R),1.,atol=1e-8,rtol=0):
        raise ValueError('only proper rigid rotations allowed')
    sp=Spatial(R@series.spatial.origin+t,series.spatial.spacing,R@series.spatial.direction)
    return FlowSeries(series.velocity@R.T,series.times_s,sp)
