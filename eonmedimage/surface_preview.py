"""Bounded LPS surface previews. Clipping affects display triangles only."""
import numpy as np

from .core.image import ImageVolume
from .reconstruction import mask_to_surface

MAX_LABELS = 8
MAX_CROSSINGS = 80000
MAX_FACES = 160000


def _crossings(mask):
    # Every intersected grid edge contributes a marching-cubes vertex.
    count = 0
    for axis in range(3):
        a = np.moveaxis(mask, axis, 0)
        count += (np.count_nonzero(a[0]) + np.count_nonzero(a[-1])
                  + np.count_nonzero(a[1:] != a[:-1]))
    return count


def reconstruct(volume, labels):
    if (not isinstance(volume, ImageVolume) or volume.kind not in ("label", "mask")
            or volume.data.size > 8_000_000):
        raise ValueError("Use a label volume of at most 8 million voxels.")
    if (not 1 <= len(labels) <= MAX_LABELS
            or any(type(i) is not int or not 0 < i < 2**64 for i in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Select one to eight distinct positive integer labels.")
    layers = {}
    crossings = faces = 0
    for label in labels:
        mask = volume.data == label
        count = int(mask.sum())
        if not count:
            raise ValueError(f"Label {label} is absent.")
        crossings += _crossings(mask)
        if crossings > MAX_CROSSINGS:
            raise ValueError("Surface detail exceeds the preview budget. Select fewer labels or a smaller region.")
        mesh = mask_to_surface(volume.with_data(mask, "mask"))
        faces += len(mesh.faces)
        if faces > MAX_FACES:
            raise ValueError("Triangle budget exceeded. Select fewer labels or a smaller region.")
        quality = mesh.quality()
        layers[label] = (mesh, dict(label=str(label), voxels=count,
            voxel_volume_mm3=float(count*np.prod(volume.spatial.spacing)),
            surface_area_mm2=quality["area_mm2"], components=quality["components"],
            triangles=len(mesh.faces),
            touches_border=any(a[0].any() or a[-1].any()
                               for a in (np.moveaxis(mask, i, 0) for i in range(3)))))
    return layers


def clip_display(mesh, center, normal):
    """Keep the positive half-space, splitting crossing triangles without caps."""
    c, n = np.asarray(center, float), np.asarray(normal, float)
    if (c.shape != (3,) or n.shape != (3,) or not np.isfinite([c,n]).all()
            or not np.isclose(np.linalg.norm(n), 1., atol=1e-8, rtol=0)):
        raise ValueError("Expected a finite LPS center and unit plane normal.")
    d = (mesh.points - c) @ n
    inside = d[mesh.faces] >= 0
    counts = inside.sum(axis=1)
    blocks = [mesh.points[mesh.faces[counts == 3]]]
    for count in (1, 2):
        # Rotate cyclically to put the lone inside/outside vertex first.
        ids = mesh.faces[counts == count]
        if not len(ids):
            continue
        start = np.argmax(inside[counts == count] == (count == 1), axis=1)
        ia, ib, ic = np.take_along_axis(ids, (start[:,None]+np.arange(3)) % 3, axis=1).T
        a, b, e = mesh.points[ia], mesh.points[ib], mesh.points[ic]
        p = a + (b-a)*(d[ia]/(d[ia]-d[ib]))[:,None]
        q = a + (e-a)*(d[ia]/(d[ia]-d[ic]))[:,None]
        if count == 1:
            blocks.append(np.stack((a,p,q), axis=1))
        else:
            blocks.extend((np.stack((p,b,e), axis=1), np.stack((p,e,q), axis=1)))
    tri = np.concatenate(blocks)
    keep = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1) > 1e-12
    if keep.sum() > MAX_FACES:
        raise ValueError("Clipped preview exceeds the triangle budget.")
    if not keep.any():
        return np.empty((0,3)), np.empty((0,3), int)
    points, indices = np.unique(tri[keep].reshape(-1,3), axis=0, return_inverse=True)
    return points, indices.reshape(-1,3)


def plane_frames(mpr):
    rows, cols = mpr["valid"].shape[1:]
    corners = np.array([[0,0,0,1],[cols-1,0,0,1],[cols-1,rows-1,0,1],
                        [0,rows-1,0,1],[0,0,0,1]])
    return [(corners @ matrix.T)[:,:3] for matrix in mpr["pixel_to_lps"]]
