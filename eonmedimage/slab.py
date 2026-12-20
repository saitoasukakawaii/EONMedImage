"""Bounded single-plane and thick-slab sampling for planar and curved reformats."""
import math

import numpy as np
from scipy.ndimage import map_coordinates

from .backend import native
from .core.image import nearest_label_indices

MAX_DEPTH_SAMPLES = 513
MAX_SAMPLES = 64_000_000
_TILE_SAMPLES = 262_144
_PROJECTIONS = ("mip", "minip", "mean")
_FIELDS = {"projection", "depth_offsets_mm", "valid_count", "center_valid", "peak_offset_mm"}


def _positive(value, name):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise ValueError(f"{name} must be positive and finite")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} out of range") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def depth_grid(projection, slab_thickness_mm, slab_step_mm, pixels):
    """Include both faces and depth zero, treating the requested step as a maximum."""
    if not isinstance(projection, str) or projection not in ("single", *_PROJECTIONS):
        raise ValueError("projection must be single, mip, minip or mean")
    if projection == "single":
        if slab_thickness_mm is not None or slab_step_mm is not None:
            raise ValueError("single planes do not take slab parameters")
        return None
    half = _positive(slab_thickness_mm, "slab_thickness_mm") / 2
    step = _positive(slab_step_mm, "slab_step_mm")
    if half < np.finfo(float).tiny or half / step > MAX_DEPTH_SAMPLES // 2:
        raise ValueError("invalid slab thickness or depth sample budget exceeded")
    n = max(1, math.ceil(half / step))
    if pixels * (2*n + 1) > MAX_SAMPLES:
        raise ValueError("slab sample budget exceeded")
    return (np.arange(-n, n+1) / n) * half


def overlay_array(shape, overlay):
    """Keep integer IDs exact and present floating binary masks as booleans."""
    dtype = overlay.data.dtype
    return np.zeros(shape, dtype=bool if dtype.kind == "f" else dtype)


def label_mask(data, view, label_id):
    """Match exact IDs within the storage range, including bool and uint64 overlays."""
    if "overlay" not in data or type(label_id) is not int or not 0 < label_id < 2**64:
        raise ValueError("exact positive integer overlay label required")
    labels = data["overlay"][view]
    maximum = 1 if labels.dtype.kind == "b" else np.iinfo(labels.dtype).max
    if label_id > maximum:
        return np.zeros(labels.shape, bool)
    support = data["center_valid"] if data.get("projection") == "mean" else data["valid"]
    return support[view] & (labels == np.asarray(label_id, dtype=labels.dtype))


class _Sampler:
    """Prepare the source once, including for non-contiguous medical IO arrays."""

    def __init__(self, image, *, single_ray=False):
        self.origin = image.spatial.origin
        self.inverse = np.linalg.inv(image.spatial.matrix)
        self.hi = np.asarray(image.shape) - 1
        self.tol = 64 * np.finfo(float).eps * max(1, self.hi.max())
        data = image.data
        if data.dtype.kind == "f" and data.dtype.itemsize not in (4, 8):
            with np.errstate(over="ignore", invalid="ignore"):
                data = data.astype(float)
            if not np.isfinite(data).all():
                raise ValueError("intensity cannot be represented as finite float64")
        self.scan_inverse = self.inverse
        if native is not None and data.flags.f_contiguous and not data.flags.c_contiguous:
            # SimpleITK imports are usually contiguous in z,y,x. Reverse the
            # index transform as well as the view, keeping labels in x,y,z.
            data = data.T
            self.scan_inverse = self.inverse[::-1]
        supported = (np.float64, np.float32, np.int16, np.uint16, np.uint8)
        direct = data.flags.c_contiguous and data.flags.aligned and data.dtype in supported
        self.use_native = native is not None and (direct or not single_ray)
        if self.use_native and not direct:
            # Avoid an implicit conversion of the entire volume on each scan.
            dtype = data.dtype if data.dtype in supported else np.float64
            data = np.require(data, dtype=dtype, requirements=["C", "A"])
        self.data = data

    def sample(self, points, normals, depths):
        if self.use_native:
            return native.scan(self.data, points, normals, depths,
                               self.origin, self.scan_inverse, self.tol)
        world = points[:, None, :] + depths[None, :, None]*normals[:, None, :]
        ijk = (world - self.origin) @ self.scan_inverse.T
        if not np.isfinite(ijk).all():
            raise ValueError("nonfinite slab coordinates")
        hi = np.asarray(self.data.shape) - 1
        inside = np.all((ijk >= -self.tol) & (ijk <= hi+self.tol), axis=-1)
        coords = np.clip(ijk[inside], 0, hi)
        values = np.full(inside.shape, np.nan)
        values[inside] = map_coordinates(self.data, coords.T, order=1, output=float,
                                         mode="nearest", prefilter=False)
        if not np.isfinite(values[inside]).all():
            raise ValueError("nonfinite slab intensity")
        return values, inside

    def labels(self, overlay, points):
        ijk = (points - self.origin) @ self.inverse.T
        indices = nearest_label_indices(np.clip(ijk, 0, self.hi), self.hi, self.tol)
        return overlay.data[tuple(indices.T)]

    def magnitude(self, points):
        """Trilinear interpolation of absolute intensities at possible signed ties.

        Gather the eight neighbors only for the affected points. Cast before
        taking abs so even the most negative signed integer is representable.
        """
        ijk = np.clip((points - self.origin) @ self.inverse.T, 0, self.hi)
        lo = ijk.astype(np.intp)
        hi = np.minimum(lo + 1, self.hi)
        f = ijk - lo

        def at(x, y):
            a = np.abs(self.data[x, y, lo[:, 2]].astype(float))
            b = np.abs(self.data[x, y, hi[:, 2]].astype(float))
            return a*(1-f[:, 2]) + b*f[:, 2]

        def along_y(x):
            return at(x, lo[:, 1])*(1-f[:, 1]) + at(x, hi[:, 1])*f[:, 1]

        return along_y(lo[:, 0])*(1-f[:, 0]) + along_y(hi[:, 0])*f[:, 0]

    def project(self, points, normals, depths, projection, out, cancellation_scale):
        if self.use_native:
            values, count, center, peak = native.project_slab(
                self.data, points, normals, depths, self.origin, self.scan_inverse,
                self.tol, projection, cancellation_scale)
            out["intensity"][:] = values
            out["valid_count"][:] = count
            out["valid"][:] = count > 0
            out["center_valid"][:] = center
            if peak is not None:
                out["peak_offset_mm"][:] = peak
            return

        values, inside = self.sample(points, normals, depths)

        def local_magnitude(rows, cols):
            return self.magnitude(points[rows] + depths[cols, None]*normals[rows])

        _reduce(values, inside, depths, projection, out, cancellation_scale, local_magnitude)


def single_planes(result, image, overlay, views, offsets, *, transpose=False):
    """Scan MPR columns or CPR stations, converting the source at most once."""
    sampler = _Sampler(image)
    batch = max(1, _TILE_SAMPLES // len(offsets))
    for i, (origins, directions) in enumerate(views):
        for start in range(0, len(origins), batch):
            rows = slice(start, start + batch)
            a, d = origins[rows], directions[rows]
            values, inside = sampler.sample(a, d, offsets)
            target = (i, slice(None), rows) if transpose else (i, rows, slice(None))
            result["intensity"][target] = values.T if transpose else values
            result["valid"][target] = inside.T if transpose else inside
            if overlay is not None:
                r, c = np.nonzero(inside)
                xyz = a[r] + offsets[c, None]*d[r]
                labels = result["overlay"][target]
                if transpose:
                    labels = labels.T
                labels[r, c] = sampler.labels(overlay, xyz)
    return result


def profile(image, point, normal, depths):
    """One intensity per depth, with NaN for every unsupported point."""
    values, _ = _Sampler(image, single_ray=True).sample(point[None], normal[None], depths)
    return values[0]


def _reduce(values, inside, depths, projection, out, cancellation_scale, local_magnitude):
    """Reduce complete rays, already ordered center first, then negative before positive."""
    count = inside.sum(axis=1, dtype=np.uint16)
    valid = count > 0
    out["valid"][:] = valid
    out["valid_count"][:] = count
    out["center_valid"][:] = inside[:, 0]
    if projection == "mean":
        # Normalize before summing to avoid overflow for large finite intensities.
        values[~inside] = 0.
        scale = np.max(np.abs(values), axis=1)
        values /= np.where(scale > 0, scale, 1.)[:, None]
        out["intensity"][valid] = values.sum(axis=1)[valid] / count[valid] * scale[valid]
        return
    maximum = projection == "mip"
    values[~inside] = -np.inf if maximum else np.inf
    winner = (np.argmax if maximum else np.argmin)(values, axis=1)
    best = values[np.arange(len(values)), winner]
    # A distant outlier can bound cancellation but cannot establish a tie.
    # Check the local stencils only where the ordinary tie test would differ.
    def threshold(peak, bound):
        eps = 32 * np.finfo(float).eps * np.maximum(np.abs(peak), bound)
        with np.errstate(over="ignore", invalid="ignore"):
            return peak - eps if maximum else peak + eps

    compare = np.greater_equal if maximum else np.less_equal
    tied = compare(values, threshold(best, 0)[:, None])
    if cancellation_scale > 0:
        possible = compare(values, threshold(best, cancellation_scale)[:, None])
        r, c = np.nonzero(possible & ~tied & inside)
        if len(r):
            local = np.maximum(local_magnitude(r, c), local_magnitude(r, winner[r]))
            tied[r, c] = compare(values[r, c], threshold(best[r], local))
    tied &= inside
    index = np.argmax(tied, axis=1)[valid]
    out["intensity"][valid] = values[valid, index]
    out["peak_offset_mm"][valid] = depths[index]


def project(result, image, overlay, projection, depths, views, *, column_offsets=None):
    """Fill [view,row,column] from (row origins, column directions, normals) in LPS.

    Process a bounded batch of complete rays at a time. No volume-sized stack
    of depth images or interpolated label planes is needed.
    """
    shape = result["valid"].shape
    result.update(projection=np.asarray(projection), depth_offsets_mm=depths,
                  valid_count=np.zeros(shape, np.uint16), center_valid=np.zeros(shape, bool))
    if projection != "mean":
        result["peak_offset_mm"] = np.full(shape, np.nan)
    sampler = _Sampler(image)
    # Opposite signs in a trilinear interpolation can cancel to zero. Bound
    # that error by the smaller magnitude on either side of zero, in image units.
    cancellation_scale = 0.
    if projection != "mean" and sampler.data.dtype.kind in "if":
        negative = -float(sampler.data.min())
        if negative > 0:
            cancellation_scale = min(negative, max(0., float(sampler.data.max())))
    if column_offsets is None:
        column_offsets = result["offset_mm"]
    ordered = depths[np.argsort(np.abs(depths), kind="stable")]
    batch = max(1, _TILE_SAMPLES // len(depths))
    size = shape[1] * shape[2]
    fields = ("valid", "intensity", "valid_count", "center_valid", "peak_offset_mm", "overlay")
    for i, (origins, directions, normals) in enumerate(views):
        flat = {k: result[k][i].reshape(-1) for k in fields if k in result}
        for start in range(0, size, batch):
            end = min(start + batch, size)
            out = {k: v[start:end] for k, v in flat.items()}
            row, col = np.divmod(np.arange(start, end), shape[2])
            points = origins[row] + column_offsets[col, None]*directions[row]
            normal = normals[row]
            sampler.project(points, normal, ordered, projection, out, cancellation_scale)
            if overlay is not None:
                if projection == "mean":
                    keep = out["center_valid"]
                    selected = points[keep]
                else:
                    keep = out["valid"]
                    selected = points[keep] + out["peak_offset_mm"][keep, None]*normal[keep]
                out["overlay"][keep] = sampler.labels(overlay, selected)
    return result


def projection_info(data, at, point, normal):
    if "projection" not in data:
        return {}
    offset = peak = None
    if "peak_offset_mm" in data and data["valid"][at]:
        offset = float(data["peak_offset_mm"][at])
        peak = (point + offset*normal).tolist()
    return {"projection": data["projection"].item(), "sample_count": len(data["depth_offsets_mm"]),
            "valid_count": int(data["valid_count"][at]), "center_valid": bool(data["center_valid"][at]),
            "peak_offset_mm": offset, "peak_lps_mm": peak}


def projection_metadata(result):
    if "projection" not in result:
        return {}
    depths = result["depth_offsets_mm"]
    projection = result["projection"].item()
    return {"version": 2, "projection": projection, "slab_thickness_mm": float(2*depths[-1]),
            "slab_step_mm": float(depths[len(depths)//2 + 1]), "sample_count": len(depths),
            "overlay_depth": "center" if projection == "mean" else "peak"}


def validate_projection(meta, data):
    """Check the additional v2 projection contract after the base reformat checks."""
    keys = _FIELDS.intersection(data)
    if meta.get("version") == 1:
        if keys or "projection" in meta:
            raise ValueError("unexpected projection in single plane archive")
        return
    mode = meta.get("projection")
    expected = _FIELDS - {"peak_offset_mm"} if mode == "mean" else _FIELDS
    if (meta.get("version") != 2 or mode not in _PROJECTIONS or keys != expected
            or data["projection"].shape != () or data["projection"].item() != mode):
        raise ValueError("invalid slab projection")
    depths = data["depth_offsets_mm"]
    valid, count, center = data["valid"], data["valid_count"], data["center_valid"]
    if (depths.ndim != 1 or depths.dtype != np.float64 or not 3 <= len(depths) <= MAX_DEPTH_SAMPLES
            or len(depths) % 2 != 1 or len(depths)*valid.size > MAX_SAMPLES
            or not np.isfinite(depths).all() or not np.all(np.diff(depths) > 0)
            or not np.isfinite(2*float(depths[-1]))):
        raise ValueError("invalid slab depth axis")
    n = len(depths)//2
    if (not np.array_equal(depths, np.arange(-n, n+1)/n * depths[-1])
            or any(meta.get(k) != v for k, v in projection_metadata(data).items())):
        raise ValueError("inconsistent slab geometry")
    if (count.shape != valid.shape or count.dtype != np.uint16 or np.any(count > len(depths))
            or not np.array_equal(count > 0, valid) or center.shape != valid.shape
            or center.dtype.kind != "b" or np.any(center & ~valid) or np.any((count > n) & ~center)):
        raise ValueError("invalid slab coverage")
    if mode == "mean":
        if "overlay" in data and np.any(data["overlay"][~center] != 0):
            raise ValueError("mean overlay outside center plane support")
    else:
        peak = data["peak_offset_mm"]
        if (peak.shape != valid.shape or peak.dtype != np.float64
                or not np.isnan(peak[~valid]).all() or np.any((peak == 0) & ~center)):
            raise ValueError("invalid slab peak depths")
        # The closed source box intersects a ray in at most one interval.
        # A supported center and peak imply support at every sample between.
        selected = peak[valid]
        indices = np.searchsorted(depths, selected)
        if (np.any(indices >= len(depths)) or not np.array_equal(depths[indices], selected)
                or np.any(center[valid] & (count[valid] <= np.abs(indices - n)))):
            raise ValueError("inconsistent slab peak coverage")
