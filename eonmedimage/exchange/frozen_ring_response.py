"""Instantaneous diagnostic of the reviewed 0D-1D-3D ring at fixed state.

The 3D cap flow is prescribed evidence, not a 3D pressure-response model.
No time advancement, pressure equilibration, or checkpoint writing.
"""
from dataclasses import dataclass
import math

import numpy as np


JUNCTION_ORDER = ("0D_to_1D", "1D_to_3D", "3D_to_0D")
STORAGE_ORDER = ("pump", "arterial", "venous")


def _vector(x, size, label):
    a = np.asarray(x, float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError("invalid " + label)
    return a


@dataclass(frozen=True)
class ElasticFace:
    """Fixed outgoing characteristic at one reconstructed elastic face.

    Area and axial flow refer to a fresh zero-duration spatial
    reconstruction, not the historical Hancock star or adjacent cell.
    """
    inlet: bool
    reference_area_m2: float
    beta_pa: float
    density_kg_m3: float
    pressure_offset_pa: float
    interior_area_m2: float
    interior_axial_flow_m3_s: float

    def __post_init__(self):
        v = (self.reference_area_m2, self.beta_pa, self.density_kg_m3,
             self.interior_area_m2, self.pressure_offset_pa,
             self.interior_axial_flow_m3_s)
        if (type(self.inlet) is not bool or not all(math.isfinite(x) for x in v)
                or min(v[:4]) <= 0.):
            raise ValueError("invalid elastic face operands")
        if abs(self.interior_velocity) >= self.interior_speed:
            raise ValueError("interior face is not subcritical")

    @property
    def interior_velocity(self):
        return (-1. if self.inlet else 1.) * self.interior_axial_flow_m3_s / self.interior_area_m2

    @property
    def interior_speed(self):
        return math.sqrt(self.beta_pa * math.sqrt(self.interior_area_m2 / self.reference_area_m2)
                         / (2. * self.density_kg_m3))

    def pressure_interval(self):
        """Open pressure interval for the connected subcritical branch."""
        w = self.interior_velocity + 4. * self.interior_speed
        offset = self.pressure_offset_pa - self.beta_pa
        lo, hi = (offset + 2. * self.density_kg_m3 * (w/k)**2 for k in (5., 3.))
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError("invalid subcritical pressure interval")
        return lo, hi

    def evaluate(self, pressure_pa):
        """Positive-inward flow and fixed-characteristic dQ_in/dp in SI."""
        p = float(pressure_pa)
        lo, hi = self.pressure_interval()
        if not math.isfinite(p) or not lo < p < hi:
            raise ValueError("pressure outside open subcritical branch")
        ratio = 1. + (p - self.pressure_offset_pa) / self.beta_pa
        if ratio <= 0.:
            raise ValueError("pressure outside positive wall-law branch")
        A = self.reference_area_m2 * ratio**2
        c = math.sqrt(self.beta_pa * ratio / (2. * self.density_kg_m3))
        u = self.interior_velocity + 4. * (self.interior_speed - c)
        if not abs(u) < c:
            raise ValueError("reconstructed port is not subcritical")
        q = -A * u
        tangent = A * (c-u) / (self.density_kg_m3 * c*c)
        if not all(math.isfinite(x) for x in (A,c,u,q,tangent)) or tangent <= 0.:
            raise ValueError("invalid elastic pressure response")
        return {"inward_flow_m3_s": q, "d_inward_flow_dp_m3_s_pa": tangent,
                "area_m2": A, "wave_speed_m_s": c, "outward_velocity_m_s": u,
                "mach": abs(u)/c}


def face_from_observation(port, *, inlet):
    """Adapt raw native observer operands; not a substitute for its full audit."""
    if (type(inlet) is not bool or type(port.get("node")) is not int
            or port["node"] != (1 if inlet else 2)
            or port.get("end") != ("inlet" if inlet else "outlet")):
        raise ValueError("wrong reviewed 1D face identity")
    face = ElasticFace(inlet, float(port["face_reference_area_m2"]),
                       float(port["face_beta_pa"]), float(port["density_kg_m3"]),
                       math.fsum([float(port["external_pressure_pa"]),
                                  float(port["diastolic_pressure_pa"])]),
                       float(port["interior_area_m2"]), float(port["interior_axial_flow_m3_s"]))
    observed = face.evaluate(port["pressure_pa"])
    q = float(port["outward_flow_m3_s"])
    dpdq = float(port["dp_doutflow_pa_s_m3"])
    q_scale = observed["area_m2"]*observed["wave_speed_m_s"]
    expected = -1./observed["d_inward_flow_dp_m3_s_pa"]
    if (not math.isfinite(q) or not math.isfinite(dpdq)
            or abs(q+observed["inward_flow_m3_s"])>2e-12*q_scale
            or abs(dpdq-expected)>2e-12*abs(expected)):
        raise ValueError("native observation differs from fixed-characteristic response")
    return face


def linearize_frozen_ring(pressure_pa, storage_pressure_pa, compliance_m3_pa,
                          resistance_pa_s_m3, faces, cap_outward_flow_m3_s):
    """Return full inward-sum residual and partial analytic Jacobians.

    Junction pressure order: 0D->1D, 1D->3D, 3D->0D.
    Storage order: pump, arterial, venous. Compliance describes the local
    storage-pressure derivative; pump does not directly feed either port.
    Resistance order: proximal, distal. Cap order: inlet, outlet.
    All derivatives hold the reconstructed 1D interior and 3D field fixed.
    The zero 3D pressure-response block is an assumption, NOT measured.
    """
    p = _vector(pressure_pa, 3, "junction pressure")
    ps = _vector(storage_pressure_pa, 3, "storage pressure")
    C = _vector(compliance_m3_pa, 3, "storage compliance")
    R = _vector(resistance_pa_s_m3, 2, "port resistance")
    cap = _vector(cap_outward_flow_m3_s, 2, "3D outward cap flow")
    if np.any(C <= 0.) or np.any(R <= 0.):
        raise ValueError("positive storage compliance and port resistance required")
    if (len(faces)!=2 or not all(isinstance(x,ElasticFace) for x in faces)
            or not faces[0].inlet or faces[1].inlet):
        raise ValueError("ordered inlet and outlet characteristics required")
    one = [faces[i].evaluate(p[i]) for i in (0,1)]
    zero = [(p[0]-ps[1])/R[0], (p[2]-ps[2])/R[1]]
    q1 = [x["inward_flow_m3_s"] for x in one]
    g1 = [x["d_inward_flow_dp_m3_s_pa"] for x in one]
    residual = np.array([math.fsum([zero[0],q1[0]]),
                         math.fsum([q1[1],-cap[0]]),
                         math.fsum([-cap[1],zero[1]])])
    Jp = np.diag([1./R[0]+g1[0],g1[1],1./R[1]])
    Jv = np.zeros((3,3))
    Jv[0,1] = -1./R[0]/C[1]
    Jv[2,2] = -1./R[1]/C[2]
    Jcap = np.array([[0.,0.],[-1.,0.],[0.,-1.]])
    if not all(np.isfinite(x).all() for x in (residual,Jp,Jv)):
        raise ValueError("nonfinite frozen ring response")
    return {"junction_order": list(JUNCTION_ORDER), "storage_order": list(STORAGE_ORDER),
            "inward_sum_m3_s": residual.tolist(),
            "d_residual_dp_m3_s_pa": Jp.tolist(),
            "d_residual_d_storage_s_inv": Jv.tolist(),
            "d_residual_d_3d_outward_flow": Jcap.tolist(),
            "inward_flow_m3_s": {"0D":list(map(float,zero)),"1D":q1,"3D":(-cap).tolist()},
            "one_dimensional_ports":one,
            "subcritical_pressure_intervals_pa":[list(f.pressure_interval()) for f in faces],
            "three_dimensional_pressure_response_evaluated":False,
            "coupled_pressure_equilibrium_solved":False,
            "native_coupled_restart_qualified":False,
            "scope":"instantaneous partial Jacobians at frozen 1D interior and 3D fields"}
