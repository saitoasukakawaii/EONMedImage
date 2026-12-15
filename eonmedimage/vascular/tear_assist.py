"""Draft-only assistance on a reviewed tear plane. No volume writes."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter
from skimage.measure import approximate_polygon, find_contours

from .tear_morphometry import MAX_VERTICES


def mask_outline(plane):
    """Trace a single closed boundary and retain handles along long straight edges."""
    curves = find_contours((plane.image == 3).astype(float), .5)
    if len(curves) != 1 or not np.array_equal(curves[0][0], curves[0][-1]):
        raise ValueError("Need one closed tear boundary without holes. Draw manually.")
    ring = approximate_polygon(curves[0], tolerance=1.)[:-1, ::-1]
    if not 3 <= len(ring) <= MAX_VERTICES:
        raise ValueError("Boundary too complex or small. Draw manually.")
    edges = np.roll(ring, -1, axis=0) - ring
    counts = np.ceil(np.linalg.norm(edges, axis=1) / 32).astype(int)
    if counts.sum() <= MAX_VERTICES:
        ring = np.vstack([p + d * (np.arange(n) / n)[:, None]
                          for p, d, n in zip(ring, edges, counts)])
    pixels = ring.tolist()
    plane.evaluate(pixels)
    return pixels


def snap_outline(plane, pixels, intensity, radius_mm=.75, min_gradient=20.):
    """Move vertices along local normals to interior peaks of absolute CTA slope."""
    if intensity is None or intensity.kind != "intensity":
        raise ValueError("Load a CTA intensity volume first.")
    if not np.isfinite([radius_mm, min_gradient]).all() or not (
            0 < radius_mm <= 5 and min_gradient > 0):
        raise ValueError("Use a positive gradient threshold and a radius up to 5 mm.")
    plane.evaluate(pixels)
    p = np.asarray(pixels, float)
    edges = np.roll(p, -1, axis=0) - p
    edges /= np.linalg.norm(edges, axis=1)[:, None]
    tangent = edges + np.roll(edges, 1, axis=0)
    normals = tangent[:, ::-1] * [-1, 1]
    normals /= np.linalg.norm(normals, axis=1)[:, None]

    # Smooth the unwindowed slice. Avoid replicated borders and incomplete profiles.
    raw = plane.intensities(intensity, plane.indices)
    gy, gx = np.gradient(gaussian_filter(raw, sigma=2.), plane.step)
    limit = min(radius_mm / plane.step, np.hypot(*raw.shape))
    if limit < 2:
        raise ValueError("Search radius spans fewer than two display samples.")
    offsets = np.linspace(-limit, limit, 2 * int(np.ceil(limit)) + 1)
    samples = p[:, None, :] + normals[:, None, :] * offsets[None, :, None]
    ij = samples[..., ::-1].transpose(2, 0, 1)
    def sample(field):
        return map_coordinates(field, ij, order=1, mode="constant", cval=np.nan)
    slope = np.abs(sample(gx)*normals[:, :1] + sample(gy)*normals[:, 1:])
    # Exclude every location whose smoothing stencil reaches outside source support.
    inside = ((plane.indices >= 0) & (plane.indices <= np.array(plane.shape)-1)).all(axis=2)
    valid = minimum_filter(inside.astype(float), size=19, mode="constant", cval=0)
    slope[sample(valid) < 1. - 1e-10] = np.nan
    candidate = p.copy()
    for i, profile in enumerate(slope):
        peaks = np.flatnonzero((profile[1:-1] >= min_gradient) &
                               (profile[1:-1] > profile[:-2]) &
                               (profile[1:-1] >= profile[2:])) + 1
        if not len(peaks):
            continue
        # Require local contrast above a ramp, and a valid path from the vertex.
        mid = len(profile)//2
        for k in peaks[np.argsort(-profile[peaks], kind="stable")]:
            left = right = k
            while left > 0 and profile[left-1] >= .99*profile[k]:
                left -= 1
            while right+1 < len(profile) and profile[right+1] >= .99*profile[k]:
                right += 1
            if left == 0 or right == len(profile)-1:
                continue
            if not np.isfinite(profile[min(mid,left-1):max(mid,right+1)+1]).all():
                continue
            if profile[k] - np.nanmin(profile) < .1 * profile[k]:
                continue
            candidate[i] = (samples[i, left] + samples[i, right]) / 2
            break
    movement = np.linalg.norm(candidate-p, axis=1) * plane.step
    moved = int(np.count_nonzero(movement > 1e-9))
    if not moved:
        raise ValueError("No eligible displacement. Keep the draft or edit manually.")
    result = candidate.tolist()
    plane.evaluate(result)
    return result, dict(moved_vertices=moved, max_shift_mm=float(movement.max()),
                        radius_mm=float(radius_mm), min_gradient=float(min_gradient))
