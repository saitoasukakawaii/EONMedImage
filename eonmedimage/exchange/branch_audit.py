"""Verify an EONMesh fluid bundle against a regenerated, closed LPS branch."""
import hashlib
from pathlib import Path

import numpy as np

from ..io.surface_exchange import _json


def _check_source(manifest, recipe, mesh_manifest, recorded_recipe):
    if (manifest["schema"] != "eonmedimage.capped-branch.v1"
            or manifest["coordinate_system"] != "LPS" or manifest["units"] != "mm"
            or recipe["units"] != "mm" or recipe["geometry"]["path"] != "geometry/lumen.vtp"):
        raise ValueError("Expected a closed branch in LPS millimetres.")
    hashes = manifest["sha256"]
    source = hashes["geometry/lumen.vtp"]
    if (not isinstance(source, str) or len(source) != 64
            or any(x not in "0123456789abcdef" for x in source)
            or mesh_manifest.get("source_sha256") != source):
        raise ValueError("Mesh source SHA-256 differs from the reviewed VTP.")
    encoded = _json(recipe)
    if hashlib.sha256(encoded).hexdigest() != hashes["eonmesh.json"] or _json(recorded_recipe) != encoded:
        raise ValueError("Mesh recipe differs from the reviewed branch.")
    ports = manifest["ports"]
    mapping = {str(p["branch_id"]): p["tag"] for p in ports}
    tags = set(mapping.values())
    if (len(tags) != len(ports) or len(ports) < 2 or 1 not in tags or 3 in tags
            or recipe["geometry"]["face_data"] != "ModelFaceID"
            or recipe["geometry"]["face_map"] != {"0": 3, **mapping}):
        raise ValueError("Branch port IDs and boundary tags disagree.")
    return tags | {3}


def _port_metrics(triangles_mm, port):
    """Use the measured patch even when TetGen has subdivided cap triangles."""
    normal = np.asarray(port["outward_lps"], dtype=float)
    origin = np.asarray(port["origin_lps_mm"], dtype=float)
    centroid = np.asarray(port["centroid_lps_mm"], dtype=float)
    if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (normal, origin, centroid))
            or abs(np.linalg.norm(normal)-1) > 1e-8 or not len(triangles_mm)
            or not np.isfinite(port["area_mm2"]) or port["area_mm2"] <= 0):
        raise ValueError("Invalid reviewed port geometry.")
    a, b, c = triangles_mm.transpose(1, 0, 2)
    vectors = np.cross(b-a, c-a) / 2
    weights = np.linalg.norm(vectors, axis=1)
    if not np.all(vectors @ normal > 0):
        raise ValueError(f"Reversed or degenerate triangle on port tag {port['tag']}.")
    measured = vectors.sum(axis=0)
    measured /= np.linalg.norm(measured)
    area = float(weights.sum())
    center = np.average((a+b+c)/3, axis=0, weights=weights)
    plane_error = float(np.max(np.abs((triangles_mm-origin) @ normal)))
    center_error = float(np.linalg.norm(center-centroid))
    area_error = abs(area/port["area_mm2"] - 1.)
    if not (plane_error <= 1e-5 and center_error <= 1e-5 and area_error <= 1e-6
            and measured @ normal >= 1-1e-6):
        raise ValueError(f"Mesh geometry differs from reviewed port tag {port['tag']}.")
    return dict(name=port["name"], branch_id=port["branch_id"], tag=port["tag"],
                triangles=len(weights), area_mm2=area, centroid_lps_mm=center.tolist(),
                outward_lps=measured.tolist(), max_plane_error_mm=plane_error,
                centroid_error_mm=center_error, relative_area_error=area_error,
                min_normal_cosine=float(np.min((vectors @ normal) / weights)))


def _worst_cells(points_m, cells, ratios, ports, count):
    # Stable ties preserve zero-based Tet4 order in volume.vtu and fluid.msh.
    indices = np.argsort(ratios, kind="stable")[:count]
    vertices = points_m[cells[indices]] * 1000.
    a, b, c, d = vertices.transpose(1, 0, 2)
    volumes = np.einsum("ij,ij->i", b-a, np.cross(c-a, d-a)) / 6.
    patch_centers = np.asarray([p["centroid_lps_mm"] for p in ports])
    result = []
    for i, points, volume in zip(indices, vertices, volumes, strict=True):
        center = points.mean(axis=0)
        distances = np.linalg.norm(patch_centers - center, axis=1)
        nearest = int(distances.argmin())
        result.append(dict(cell_index=int(i), centroid_lps_mm=center.tolist(),
                           vertices_lps_mm=points.tolist(), vol_mm3=float(volume),
                           mean_ratio=float(ratios[i]), nearest_port=ports[nearest]["name"],
                           nearest_port_tag=ports[nearest]["tag"],
                           distance_to_port_mm=float(distances[nearest])))
    return result


def audit_mesh(branch_manifest, recipe, mesh_dir, *, worst_count=8):
    """Read verified Tet4 metrics and compare measured boundaries to the reviewed caps.

    The caller supplies the original EONMedImage manifest and recipe. Nearest
    port distance is from the cell centroid to the measured cap area centroid.
    """
    if type(worst_count) is not int or not 1 <= worst_count <= 100:
        raise ValueError("Select 1–100 worst cells.")
    import meshio
    from eonmesh.config import load_json
    from eonmesh.topology import audit_bundle

    root = Path(mesh_dir)
    inventory = {"boundaries.vtu", "eonsim.json", "fluid.msh", "manifest.json",
                 "quality.json", "recipe.json", "volume.vtu"}
    if "repair" in recipe:
        inventory.update({"repair.json", "repair_before.vtu"})
    if (root.is_symlink() or not root.is_dir() or {p.name for p in root.iterdir()} != inventory
            or any((root/name).is_symlink() or not (root/name).is_file() for name in inventory)):
        raise ValueError("Expected a complete fluid mesh without links or extra files.")
    mesh_manifest = load_json(root / "manifest.json")
    expected = _check_source(branch_manifest, recipe, mesh_manifest, load_json(root / "recipe.json"))

    # audit_bundle first calls eonmesh.bundle.check, which verifies file hashes,
    # recomputes cell metrics, compares MSH to VTU and verifies any repair.
    topology = audit_bundle(root)
    if not topology["strict_pass"] or set(topology["domains"]) != {"fluid"}:
        raise ValueError("Mesh failed strict single-fluid topology.")
    domain = topology["domains"]["fluid"]
    patches = domain["patches"]
    if (domain["region"] != 10 or domain["boundary"]["components"] != 1
            or set(patches) != {str(t) for t in expected}
            or any(p["components"] != 1 for p in patches.values())):
        raise ValueError("Mesh boundary tags or connected components differ from the branch.")

    surface = meshio.read(root / "boundaries.vtu")
    tags = surface.get_cell_data("BoundaryID", "triangle")
    faces = surface.get_cells_type("triangle")
    points = surface.points * 1000.
    ports = [_port_metrics(points[faces[tags == p["tag"]]], p) for p in branch_manifest["ports"]]
    a, b, c = points[faces[tags == 3]].transpose(1, 0, 2)
    wall_area = float(np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()/2)
    expected_wall = branch_manifest["quality"]["area_mm2"] - sum(p["area_mm2"] for p in branch_manifest["ports"])
    if not np.isclose(wall_area, expected_wall, rtol=1e-6, atol=0):
        raise ValueError("Mesh wall area differs from the reviewed branch.")

    volume = meshio.read(root / "volume.vtu")
    cells = volume.get_cells_type("tetra")
    ratios = volume.get_cell_data("MeanRatio", "tetra")
    total = float(volume.get_cell_data("Volume_m3", "tetra").sum() * 1e9)
    if not np.isclose(total, branch_manifest["quality"]["signed_volume_mm3"], rtol=1e-6, atol=0):
        raise ValueError("Tet4 volume differs from the reviewed branch.")
    repair = None
    if "repair" in recipe:
        receipt = load_json(root / "repair.json")
        repair = dict(moved_nodes=receipt["moved_nodes"], accepted_moves=receipt["accepted_moves"],
                      before=receipt["before"]["mean_ratio"], after=receipt["after"]["mean_ratio"])
    return dict(points=len(volume.points), tetrahedra=len(cells), volume_mm3=total,
                mean_ratio=load_json(root / "quality.json")["mean_ratio"], strict_pass=True,
                ports=ports, wall_area_mm2=wall_area, repair=repair,
                worst_cells=_worst_cells(volume.points, cells, ratios, ports, worst_count))
