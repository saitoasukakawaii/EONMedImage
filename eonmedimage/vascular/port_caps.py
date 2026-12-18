"""Planar Delaunay caps sharing each reviewed wall edge exactly."""
import math

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
from skimage.measure import points_in_poly

from ..reconstruction import Surface, _closed_vertex_links
from .track_quality import contacts


MAX_CANDIDATES = 65_536
MAX_ADDED_POINTS = 12_000


def _triangulate(rim, spacing, remaining):
    # Anchor the triangular lattice at the path-plane intersection. The factor
    # 1.2 covers the shorter vertical step (sqrt(3)/2) in the staggered rows.
    radius = float(np.abs(rim).max()) / spacing * 1.2
    if not math.isfinite(radius) or radius > math.isqrt(MAX_CANDIDATES):
        raise ValueError("Cap point budget exceeded. Increase the spacing.")
    m = math.ceil(radius)
    if (2*m+1)**2 > MAX_CANDIDATES:
        raise ValueError("Cap point budget exceeded. Increase the spacing.")
    a, b = np.mgrid[-m:m+1, -m:m+1]
    lattice = spacing * np.stack([a + .5*(b % 2), b*math.sqrt(.75)], axis=-1).reshape(-1, 2)
    inside = points_in_poly(lattice, rim)
    grid = lattice[inside & (cKDTree(rim).query(lattice)[0] > .7*spacing)]
    if not len(grid):
        raise ValueError("No interior cap samples. Reduce the spacing.")
    if len(grid) > remaining:
        raise ValueError("Combined cap point budget exceeded. Increase the spacing.")
    xy = np.vstack([rim, grid])
    try:
        faces = Delaunay(xy).simplices
    except QhullError as exc:
        raise ValueError("Could not triangulate this port. Review the plane and spacing.") from exc
    faces = faces[points_in_poly(xy[faces].mean(axis=1), rim)]
    a, b, c = xy[faces].transpose(1, 0, 2)
    area2 = np.linalg.det(np.stack([b-a, c-a], axis=1))
    faces = faces[area2 > 1e-12]

    # Unconstrained Delaunay can bridge a concavity. Accept only a complete
    # disk with every original rim edge, no extra boundaries and no dropped IDs.
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    required = np.arange(len(rim))
    boundary = np.sort(np.column_stack([required, np.roll(required, -1)]), axis=1)
    if (len(faces) != len(rim) + 2*len(grid) - 2 or np.any(counts > 2)
            or len(np.unique(faces)) != len(xy)
            or not np.array_equal(edges[counts == 1], np.unique(boundary, axis=0))):
        raise ValueError("Cap does not preserve the complete rim. Review the plane or spacing.")
    return grid, faces


def refined_caps(branch, spacing):
    """Return a closed mesh, original ModelFaceIDs and per-cap measurements."""
    if type(spacing) not in (float, int) or not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Finite positive cap spacing required.")
    wall = branch.wall
    points, faces, ids = [wall.points], [wall.faces], [np.zeros(len(wall.faces), np.int32)]
    added = 0
    records = []
    for port in branch.ports:
        loop = np.asarray(port["loop"])
        origin = np.asarray(port["origin_lps_mm"])
        normal = np.asarray(port["outward_lps"])
        u = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
        u /= np.linalg.norm(u)
        basis = np.column_stack([u, np.cross(normal, u)])
        ring = wall.points[loop]
        grid, triangles = _triangulate((ring-origin) @ basis, spacing, MAX_ADDED_POINTS-added)
        interior = origin + grid @ basis.T
        a, b, c = np.vstack([ring, interior])[triangles].transpose(1, 0, 2)
        vectors = np.cross(b-a, c-a)
        area2 = np.linalg.norm(vectors, axis=1)
        area = float(area2.sum()/2)
        if (np.any(vectors @ normal <= 1e-12)
                or not np.isclose(area, port["area_mm2"], rtol=1e-6, atol=1e-10)):
            raise ValueError("Refined cap changed the opening area or orientation.")
        ratios = 2*math.sqrt(3)*area2 / ((b-a)**2 + (c-a)**2 + (b-c)**2).sum(axis=1)
        records.append(dict(branch_id=port["id"], name=port["name"], area_mm2=area,
                            centroid_lps_mm=np.average((a+b+c)/3, axis=0, weights=area2).tolist(),
                            outward_lps=port["outward_lps"], origin_lps_mm=port["origin_lps_mm"],
                            triangles=len(triangles), added_points=len(grid),
                            minimum_mean_ratio=float(ratios.min())))
        indices = np.r_[loop, len(wall.points)+added+np.arange(len(grid))]
        points.append(interior)
        faces.append(indices[triangles])
        ids.append(np.full(len(triangles), port["id"], np.int32))
        added += len(grid)
    mesh = Surface(np.vstack(points), np.vstack(faces))
    _closed_vertex_links(mesh)
    volume = mesh.quality()["signed_volume_mm3"]
    reference = branch.surface(list(branch.caps))[0].quality()["signed_volume_mm3"]
    if volume <= 0 or not np.isclose(volume, reference, rtol=1e-6, atol=1e-10):
        raise ValueError("Cap refinement changed the enclosed volume.")
    if contacts(mesh)["contact_pairs"]:
        raise ValueError("Refined surface has self-contact. Review the cuts.")
    return mesh, np.concatenate(ids), records
