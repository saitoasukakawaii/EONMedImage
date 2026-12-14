"""Reference-domain P1 comparison across verified axial-refinement arms.

The two tetrahedral quadratures sample both grids. They are exact for
squared P1 differences on a shared tetrahedral partition; when cells
cross the other grid's internal faces the reported integrals are
quadrature estimates, not exact common-refinement integrals.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from active_matched_study import check_plan, verify_arm
from active_cycle_audit import load_states
from active_torsion_audit import joined_reference
from active_evidence_review import _json, _payload
from eonmedimage.exchange.bundle import digest

MAX_CELLS = 4096
MAX_PHASES = 512
FIELDS = {
    "fluid_velocity": ("fluid", "physical", (0, 1, 2), "m/s"),
    "fluid_pressure": ("fluid", "physical", (3,), "Pa"),
    "ale_displacement": ("fluid", "physical", (4, 5, 6), "m"),
    "solid_displacement": ("solid", "solid_d", (0, 1, 2), "m"),
    "solid_velocity": ("solid", "physical", (7, 8, 9), "m/s"),
}
A = (5 + 3*np.sqrt(5))/20
B = (5 - np.sqrt(5))/20
QUAD = B + (A-B)*np.eye(4)


class TetGrid:
    """Small verified reference grids; no extrapolation or nearest-node fallback."""
    def __init__(self, points, cells):
        self.points = np.asarray(points, float)
        self.cells = np.asarray(cells)
        p, c = self.points, self.cells
        if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
                or c.ndim != 2 or c.shape[1] != 4 or c.dtype.kind not in "iu"
                or not 1 <= len(c) <= MAX_CELLS or c.min() < 0 or c.max() >= len(p)
                or any(len(set(row)) != 4 for row in c)
                or len({tuple(sorted(row)) for row in c}) != len(c)):
            raise ValueError("bounded finite distinct Tet4 cells required")
        self.vertices = p[c]
        self.origin = self.vertices[:, 0]
        mat = (self.vertices[:, 1:] - self.vertices[:, :1]).transpose(0, 2, 1)
        scale = np.linalg.norm(mat, axis=(1, 2))
        det = np.linalg.det(mat)
        if np.any(scale <= 0) or np.any(abs(det) <= 1e-12*scale**3):
            raise ValueError("degenerate reference tetrahedron")
        self.inverse = np.linalg.inv(mat)
        self.volume = abs(det)/6
        self.low = self.vertices.min(axis=1)
        self.high = self.vertices.max(axis=1)
        self.tolerance = 2e-11*max(float(np.ptp(p, axis=0).max()), 1e-12)

    def samples(self):
        x = np.einsum("qa,cad->cqd", QUAD, self.vertices).reshape(-1, 3)
        nodes = np.repeat(self.cells, 4, axis=0)
        w = np.tile(QUAD, (len(self.cells), 1))
        measure = np.repeat(self.volume/4, 4)
        return x, nodes, w, measure

    def locate(self, samples):
        x = np.asarray(samples, float)
        if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all()
                or len(x) > 4*MAX_CELLS):
            raise ValueError("bounded finite reference query points required")
        nodes = np.empty((len(x), 4), int)
        weights = np.empty((len(x), 4))
        for i, q in enumerate(x):
            candidates = np.flatnonzero(np.all(
                (q >= self.low-self.tolerance) & (q <= self.high+self.tolerance), axis=1))
            if not len(candidates):
                raise ValueError("reference domain coverage gap")
            tail = np.einsum("cij,cj->ci", self.inverse[candidates], q-self.origin[candidates])
            w = np.column_stack((1-tail.sum(axis=1), tail))
            inside = np.flatnonzero(np.all((w >= -2e-10) & (w <= 1+2e-10), axis=1))
            if not len(inside):
                raise ValueError("reference domain coverage gap")
            # More than one strict interior would indicate overlapping cells.
            if np.count_nonzero(np.all(w[inside] > 2e-10, axis=1)) > 1:
                raise ValueError("overlapping tetrahedron interiors")
            k = inside[0]
            nodes[i] = self.cells[candidates[k]]
            ww = np.clip(w[k], 0, 1)
            weights[i] = ww/ww.sum()
        return nodes, weights


def field_array(value, grid):
    a = np.asarray(value, float)
    if a.ndim == 2:
        a = a[:, :, None]
    if (a.ndim != 3 or a.shape[1] != len(grid.points)
            or not 1 <= len(a) <= MAX_PHASES or not 1 <= a.shape[2] <= 3
            or not np.isfinite(a).all()):
        raise ValueError("complete bounded P1 phase field required")
    return a


class CrossGrid:
    def __init__(self, a, b):
        self.a, self.b = a, b
        va, vb = float(a.volume.sum()), float(b.volume.sum())
        if not np.isclose(va, vb, rtol=1e-10, atol=0):
            raise ValueError("reference domain measures differ")
        self.maps = []
        for grid in (a, b):
            x, _, _, measure = grid.samples()
            # Locate in both grids, including the sampling grid, to catch
            # overlap at the quadrature points and prevent extrapolation.
            self.maps.append((a.locate(x), b.locate(x), measure))

    def compare(self, values_a, values_b):
        a, b = field_array(values_a, self.a), field_array(values_b, self.b)
        if a.shape[0] != b.shape[0] or a.shape[2] != b.shape[2]:
            raise ValueError("matched phase/component counts required")
        reports = []
        for (na, wa), (nb, wb), measure in self.maps:
            error, norm_a, norm_b, maximum = 0., 0., 0., 0.
            peak_phase = 0
            phase_rms = []
            for k in range(len(a)):
                x = np.einsum("qa,qad->qd", wa, a[k, na])
                y = np.einsum("qa,qad->qd", wb, b[k, nb])
                d2 = np.sum((x-y)**2, axis=1)
                err = float(measure@d2)
                error += err
                norm_a += float(measure@np.sum(x*x, axis=1))
                norm_b += float(measure@np.sum(y*y, axis=1))
                peak = float(np.sqrt(d2.max()))
                if peak > maximum:
                    maximum, peak_phase = peak, k+1
                phase_rms.append(float(np.sqrt(err/measure.sum())))
            normalizer = max(norm_a, norm_b)
            reports.append({
                "spacetime_rms": float(np.sqrt(error/(len(a)*measure.sum()))),
                "relative_l2_symmetric": float(np.sqrt(error/normalizer)) if normalizer>0 else None,
                "sampled_max": maximum, "sampled_max_phase": peak_phase or None,
                "phase_rms": phase_rms,
            })
        x, y = reports
        return {"grid_a_quadrature": x, "grid_b_quadrature": y,
                "rms_quadrature_disagreement": abs(x["spacetime_rms"]-y["spacetime_rms"]),
                "scope": "reference-domain quadrature estimate, no extrapolation or exact common-refinement claim"}


def load_arm(study, plan, name, entry):
    import meshio
    verified = verify_arm(study, plan, name, entry)
    archive = entry/"archive"
    root, res = archive/"inputs", archive/"results"
    f = _json(root/"fixture.json")
    joined, si = joined_reference(root)
    fm, sm = meshio.read(root/"ale/fluid.msh"), meshio.read(root/"ale/solid.msh")
    grids = {"fluid": TetGrid(fm.points, fm.get_cells_type("tetra")),
             "solid": TetGrid(sm.points, sm.get_cells_type("tetra"))}
    ids = {"fluid": np.arange(len(fm.points)), "solid": si}
    count = verified["accepted_complete_cycles"]
    states, names, _ = load_states(res, {**f, "cycles": count}, _json(root/"native/cardio1d.yaml"), len(joined))
    lookup = {name:i for i,name in enumerate(names)}
    fields = {}
    for field, (domain, kind, components, _) in FIELDS.items():
        cols = [lookup[f"3d.node.{int(i)+1}.{kind}.{c}"] for i in ids[domain] for c in components]
        fields[field] = states[:, cols].reshape(count, f["phases"], len(ids[domain]), len(components))
    # Prevent receipt or data replacement between replay and field extraction.
    if digest(archive/"manifest.json") != verified["manifest_sha256"] or _payload(archive) != _json(archive/"manifest.json")["files"]:
        raise ValueError("archive changed during field extraction")
    return {"receipt": verified, "fixture":f, "grids":grids, "fields":fields}


def compare_arms(a, b):
    fa, fb = a["fixture"], b["fixture"]
    if (fa["period_s"],fa["phases"]) != (fb["period_s"],fb["phases"]):
        raise ValueError("spatial comparison requires identical phase grids")
    maps = {d:CrossGrid(a["grids"][d],b["grids"][d]) for d in ("fluid","solid")}
    result = {}
    pairs = {"third_beat":(2,2)}
    if a["receipt"]["passed"] and b["receipt"]["passed"]:
        pairs["last_qualified_beat"]=(-1,-1)
    for scope,(i,j) in pairs.items():
        if any(len(x)<3 for x in (next(iter(a["fields"].values())),next(iter(b["fields"].values())))):
            raise ValueError("third complete beat required")
        result[scope] = {
            f: {"units":u, **maps[d].compare(a["fields"][f][i],b["fields"][f][j])}
            for f,(d,_,_,u) in FIELDS.items()}
    if "last_qualified_beat" not in result:
        result["last_qualified_beat"]={"state":"NOT_BOTH_QUALIFIED"}
    return result


def review(study, output, expected_sha=None):
    study, output = Path(study), Path(output)
    plan = check_plan(study, expected_sha)
    plan_sha = digest(study/"plan.json")
    names = ("baseline","axial-fine","axial-finer")
    arms, status = {}, {}
    for name in names:
        entry = output/"evidence"/name
        if not entry.exists() and not entry.is_symlink():
            status[name]={"state":"MISSING_EVIDENCE"}
            continue
        try:
            arms[name]=load_arm(study,plan,name,entry)
            status[name]={"state":"VERIFIED",**arms[name]["receipt"]}
        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
            status[name]={"state":"INVALID_EVIDENCE","reason":str(exc)}
    results = {}
    for a,b in zip(names,names[1:]):
        key=a+"__"+b
        if a not in arms or b not in arms:
            results[key]={"state":"INCOMPLETE_PAIR"}
            continue
        try:
            results[key]=compare_arms(arms[a],arms[b])
        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
            results[key]={"state":"INVALID_COMPARISON","reason":str(exc)}
    if digest(study/"plan.json")!=plan_sha:
        raise ValueError("study plan changed during review")
    return {"schema":"eonmedimage.active-cross-grid-field-review","version":1,
            "plan_sha256":plan_sha,"arms":status,"comparisons":results,
            "full_spatial_convergence_qualified":False,
            "scope":"matched reference-domain axial refinement fields only; current-domain error and asymptotic order not certified"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--expected-sha256")
    a=p.parse_args();print(json.dumps(review(a.study,a.output,a.expected_sha256),indent=2,allow_nan=False))
