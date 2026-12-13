"""Independent dense reference Tet4 solid modal diagnostic (SI units).

Small reviewed synthetic fixtures only. Not a native FSI tangent, a coupled
Floquet analysis, or evidence that a physical support is clinically valid.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

MAX_NODES = 256


def _finite(a, shape, name):
    x = np.asarray(a, dtype=float)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError("invalid " + name)
    return x


def _connectivity(a, width, n, name):
    a = np.asarray(a)
    if (a.ndim != 2 or a.shape[1] != width or not len(a)
            or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n
            or any(len(set(row)) != width for row in a)
            or len({tuple(sorted(row)) for row in a}) != len(a)):
        raise ValueError("invalid " + name)
    return a


def _nonnegative(x, name):
    if isinstance(x, (bool, np.bool_)) or not np.isfinite(x) or x < 0:
        raise ValueError("invalid " + name)
    return float(x)


def tet4_matrices(x, young, poisson, density):
    """Small-strain isotropic tangent and consistent translational mass."""
    x = _finite(x, (4, 3), "tetrahedron")
    if (not np.isfinite([young, poisson, density]).all()
            or young <= 0 or density <= 0 or not -1 < poisson < .5):
        raise ValueError("invalid elastic parameters")
    edge = x[1:] - x[0]
    scale = np.max(np.linalg.norm(edge, axis=1))
    if scale == 0:
        raise ValueError("degenerate tetrahedron")
    det = np.linalg.det(edge / scale)
    if abs(det) <= 1e-12:
        raise ValueError("degenerate tetrahedron")
    volume = abs(det) * scale**3 / 6
    # Rows of edge are x_i-x_0. Columns of its inverse are the
    # gradients of N_1, N_2, N_3, represented below as rows.
    g = np.linalg.inv(edge / scale).T / scale
    grad = np.vstack((-g.sum(axis=0), g))
    B = np.zeros((6, 12))
    for a, (gx, gy, gz) in enumerate(grad):
        B[:, 3*a:3*a+3] = [[gx, 0, 0], [0, gy, 0], [0, 0, gz],
                            [gy, gx, 0], [0, gz, gy], [gz, 0, gx]]
    mu = young / (2 * (1 + poisson))
    lam = young * poisson / ((1 + poisson) * (1 - 2*poisson))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[:3, :3] += 2*mu*np.eye(3)
    D[3:, 3:] = mu*np.eye(3)
    K = volume * (B.T @ D @ B)
    M = density * volume/20 * np.kron(np.ones((4, 4))+np.eye(4), np.eye(3))
    return K, M


def _dofs(ids):
    return (3*np.asarray(ids)[:, None] + np.arange(3)).ravel()


def solid_matrices(points, cells, young, poisson, density):
    points = np.asarray(points, float)
    if (points.ndim != 2 or points.shape[1] != 3
            or not 4 <= len(points) <= MAX_NODES or not np.isfinite(points).all()):
        raise ValueError("small finite reference solid required")
    cells = _connectivity(cells, 4, len(points), "Tet4 connectivity")
    if len(np.unique(cells)) != len(points):
        raise ValueError("unused solid nodes")
    K = np.zeros((3*len(points), 3*len(points)))
    M = np.zeros_like(K)
    for ids in cells:
        k, m = tet4_matrices(points[ids], young, poisson, density)
        ij = np.ix_(_dofs(ids), _dofs(ids))
        K[ij] += k
        M[ij] += m
    return K, M


def axis_rotation(points, axis, center):
    if type(axis) is not int or axis not in (0, 1, 2):
        raise ValueError("Cartesian axis required")
    return np.cross(np.eye(3)[axis], points-_finite(center, (3,), "axis center"))


def face_operators(points, faces, axis, center):
    """Unit normal and circumferential consistent Tri3 projection matrices.

    A normal is constant per reference planar face. Circumferential unit
    directions are defined per node, not at the face center.
    """
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("invalid reference points")
    faces = _connectivity(faces, 3, len(points), "support triangles")
    N = np.zeros((3*len(points), 3*len(points)))
    T = np.zeros_like(N)
    rotation = axis_rotation(points, axis, center)
    for ids in faces:
        x = points[ids]
        area_vector = np.cross(x[1]-x[0], x[2]-x[0])
        double_area = np.linalg.norm(area_vector)
        if not np.isfinite(double_area) or double_area <= 0:
            raise ValueError("degenerate support triangle")
        normals = np.broadcast_to(area_vector / double_area, (3, 3))
        tangents = rotation[ids]
        radius = np.linalg.norm(tangents, axis=1)
        if np.any(radius <= 0):
            raise ValueError("support node on circumferential axis")
        tangents = tangents / radius[:, None]
        mass = double_area/24 * (np.ones((3, 3))+np.eye(3))
        ij = np.ix_(_dofs(ids), _dofs(ids))
        for out, directions in ((N, normals), (T, tangents)):
            out[ij] += np.einsum("ab,ai,bj->aibj", mass, directions,
                                 directions).reshape(9, 9)
    return N, T


def constrained_modes(K, M, fixed, axis_vector):
    """Generalized elastic eigenpairs after eliminating prescribed DOFs."""
    K, M = np.asarray(K, float), np.asarray(M, float)
    n = len(K)
    if K.shape != (n, n) or M.shape != K.shape or not np.isfinite(K).all() or not np.isfinite(M).all():
        raise ValueError("invalid modal matrices")
    fixed = np.asarray(fixed)
    if fixed.ndim != 1 or fixed.dtype.kind not in "iu" or (len(fixed) and (fixed.min() < 0 or fixed.max() >= n)):
        raise ValueError("invalid prescribed DOFs")
    free = np.setdiff1d(np.arange(n), fixed)
    if not len(free):
        raise ValueError("no free solid DOFs")
    a = _finite(axis_vector, (n,), "axial rigid vector")
    if len(fixed) and np.max(np.abs(a[fixed])) > 1e-12 * max(np.max(abs(a)), 1e-30):
        raise ValueError("axial rotation violates prescribed DOFs")
    sub = np.ix_(free, free)
    k, m, a = K[sub], M[sub], a[free]
    if not np.allclose(k, k.T, rtol=1e-12, atol=1e-13) or not np.allclose(m, m.T, rtol=1e-12, atol=1e-13):
        raise ValueError("nonsymmetric modal matrices")
    values, vectors = eigh(k, m, check_finite=True)
    tol = max(1., np.max(abs(values))) * 1e-10
    if np.any(values < -tol):
        raise ValueError("indefinite reference elastic tangent")
    inertia = float(a @ m @ a)
    if inertia <= 0:
        raise ValueError("zero axial modal inertia")
    overlap = (vectors.T @ m @ a)**2/inertia
    # Grouped mass overlap is invariant under rotations of a degenerate
    # eigenspace; individual eigenvectors in that space are not unique.
    return {"free_dofs": int(len(free)), "numerical_zero_tolerance_s2": float(tol),
            "numerical_zero_modes": int(np.count_nonzero(abs(values)<=tol)),
            "axial_zero_space_mass_fraction": float(overlap[abs(values)<=tol].sum()),
            "lowest_eigenvalues_s2": values[:min(12,len(values))].tolist(),
            "axial_rayleigh_s2": float(a @ k @ a / inertia),
            "axial_inertia_kg_m2": inertia}


def support_balance(points, operator, displacement, velocity, stiffness, damping, axis, center):
    """Reference support restoring force, virtual-work and torque accounting.

    Returns reaction on solid, not on fluid. It is not the missing native
    fluid-solid interfacial traction or a complete angular momentum ledger.
    """
    points = np.asarray(points, float)
    n = 3*len(points)
    d = _finite(displacement, (len(points), 3), "displacement").ravel()
    v = _finite(velocity, (len(points), 3), "velocity").ravel()
    H = _finite(operator, (n,n), "support operator")
    k, c = _nonnegative(stiffness, "stiffness"), _nonnegative(damping, "damping")
    force = -H @ (k*d+c*v)
    center = _finite(center, (3,), "axis center")
    q = axis_rotation(points, axis, center).ravel()
    moment = np.cross(points-center, force.reshape(-1,3)).sum(axis=0)
    return {"force_n": force.reshape(-1,3), "moment_nm": moment,
            "axial_virtual_work_nm": float(q@force),
            "spring_energy_j": float(.5*k*(d@H@d)),
            "dissipation_w": float(c*(v@H@v)),
            "power_on_wall_w": float(v@force)}


def diagnose(points, cells, faces, fixed, *, young, poisson, density,
             axis, center, normal_stiffness, normal_damping,
             theta_stiffness, theta_damping):
    """Compare bulk, normal-only, and circumferential-support variants."""
    points = np.asarray(points, float)
    K, M = solid_matrices(points, cells, young, poisson, density)
    N, T = face_operators(points, faces, axis, center)
    q = axis_rotation(points, axis, center).ravel()
    kn, cn = _nonnegative(normal_stiffness, "normal stiffness"), _nonnegative(normal_damping, "normal damping")
    kt, ct = _nonnegative(theta_stiffness, "theta stiffness"), _nonnegative(theta_damping, "theta damping")
    base = K+kn*N
    normal = constrained_modes(base, M, fixed, q)
    supported = constrained_modes(base+kt*T, M, fixed, q)
    inertia = normal["axial_inertia_kg_m2"]
    # A one-coordinate Galerkin estimate, NOT a coupled eigenvalue or a
    # fitted growth rate. Elastic coupling to nonrigid modes is omitted.
    def estimate(k, c):
        stiffness = float(q@(base+k*T)@q)
        damping = float(q@(cn*N+c*T)@q)
        omega = np.sqrt(max(stiffness/inertia, 0.))
        return {"theta_stiffness_pa_m": k, "theta_damping_pa_s_m": c,
                "projected_stiffness_nm": stiffness,
                "projected_damping_nm_s": damping,
                "rayleigh_omega_rad_s": float(omega),
                "projected_damping_ratio": float(damping/(2*inertia*omega)) if omega>0 else None}
    return {"scope": "independent small-strain reference solid only; not native FSI tangent or Floquet stability",
            "nodes": len(points), "tetrahedra": len(cells), "support_faces": len(faces),
            "bulk_only": constrained_modes(K,M,fixed,q),
            "normal_only": normal, "normal_plus_theta": supported,
            "unit_normal_axial_projection_m4": float(q@N@q),
            "unit_theta_axial_projection_m4": float(q@T@q),
            "projected_support_sensitivity": [estimate(f*kt,f*ct) for f in (0.,.25,1.,4.)]}


def audit_fixture(root):
    """Read exact reviewed fixture/mesh; do not regenerate or launch a solve."""
    from eonmedimage.exchange.ale_ports import verify_ale
    from eonmedimage.exchange.bundle import digest
    import meshio
    root = Path(root)
    verify_ale(root/"mesh", root/"ale")
    fixture = json.loads((root/"fixture.json").read_text(encoding="utf-8"))
    if (fixture.get("schema") != "eonmedimage.synthetic-native-0d1d3d"
            or fixture.get("version") != 1 or fixture.get("reviewed") is not True
            or fixture["native_fsi_manifest_sha256"] != digest(root/"ale/manifest.json")):
        raise ValueError("reviewed synthetic source identity mismatch")
    spec = json.loads((root/"ale/reviewed-spec.json").read_text(encoding="utf-8"))
    cfg = json.loads((root/"ale/case.yaml").read_text(encoding="utf-8"))
    support = fixture.get("circumferential_support")
    if not support or support.get("reviewed") is not True or support["tag"] != 14:
        raise ValueError("explicit reviewed circumferential support required for matched comparison")
    mesh = meshio.read(root/"ale/solid.msh")
    triangles = mesh.get_cells_type("triangle")
    tags = mesh.get_cell_data("gmsh:physical","triangle")
    cells = mesh.get_cells_type("tetra")
    fixed = set()
    for constraint in cfg["fsi"]["domains"]["solid_constraints"]:
        ids = np.unique(triangles[tags==constraint["tag"]])
        if not len(ids):
            raise ValueError("missing constrained boundary")
        fixed.update(3*int(i)+j for i in ids for j in constraint["components"])
    normal = spec["wall_supports"][0]
    p = spec["physics"]
    report = diagnose(mesh.points,cells,triangles[tags==14],np.array(sorted(fixed),int),
                      young=p["young"],poisson=p["poisson"],density=p["solid_density"],
                      axis=support["axis"],center=support["center_lps_m"],
                      normal_stiffness=normal["stiffness"],normal_damping=normal["damping"],
                      theta_stiffness=support["stiffness_pa_m"],theta_damping=support["damping_pa_s_m"])
    return {**report,"schema":"eonmedimage.reference-solid-modal","version":1,
            "fixture_sha256":digest(root/"fixture.json"),
            "ale_manifest_sha256":digest(root/"ale/manifest.json"),
            "solid_mesh_sha256":digest(root/"ale/solid.msh")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture",type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_fixture(args.fixture),indent=2,allow_nan=False))
