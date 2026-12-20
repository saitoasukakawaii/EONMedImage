"""Multiscale tubular enhancement on the source xyz grid in physical units."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy import ndimage as ndi

from .backend import native
from .core.image import ImageVolume, fingerprint, nearest_label_indices


@dataclass(frozen=True)
class Enhancement:
    response: ImageVolume
    scale_mm: ImageVolume
    sigmas_mm: tuple[float, ...]
    polarity: str
    gamma: float
    source_sha256: str
    roi_sha256: str | None

    @property
    def roi_supplied(self):
        return self.roi_sha256 is not None


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} out of range") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _scales(sigmas_mm, spacing):
    if not isinstance(sigmas_mm, (tuple, list, np.ndarray)) or np.ndim(sigmas_mm) != 1:
        raise ValueError("supply a list of physical scales")
    if not 1 <= len(sigmas_mm) <= 8:
        raise ValueError("supply one to eight physical scales")
    scales = tuple(sorted(_number(x, "sigma") for x in sigmas_mm))
    # Header spacing may have been rounded to float32, e.g. by NIfTI.
    if (scales[0] < .5*(1-1e-7)*float(max(spacing))
            or scales[-1] > 16*(1+1e-7)*float(min(spacing))
            or scales[0] < float(np.finfo(np.float32).tiny)
            or scales[-1] > float(np.finfo(np.float32).max)):
        raise ValueError("each sigma must span 0.5 to 16 voxels on every axis")
    if len(np.unique(np.asarray(scales, np.float32))) != len(scales):
        raise ValueError("scales must be distinct in the float32 scale map")
    return scales


def _radius(sigma):
    extent = 4*sigma
    # Keep the same support after float32 header rounding at an integer radius.
    return round(extent) if math.isclose(extent, round(extent), rel_tol=1e-7) else math.ceil(extent)


def _kernels(sigma):
    """Zero, first and second Gaussian derivatives for correlation along one axis.

    Correct discrete moments after truncation. A ramp has normalized derivative
    sigma, and a quadratic has normalized second derivative 2*sigma**2.
    Here sigma = physical scale / spacing for this axis.
    """
    radius = _radius(sigma)
    x = np.arange(-radius, radius+1, dtype=float)
    smooth = np.exp(-.5*(x/sigma)**2)
    smooth /= smooth.sum()
    second_moment = smooth @ (x*x)
    first = smooth*x*(sigma/second_moment)
    second = smooth*(x*x - second_moment)
    second *= 2*sigma**2 / (second @ (x*x))
    # Eliminate any remaining constant response from rounding the weights.
    second[radius] -= second.sum()
    return smooth, first, second


def _hessian(data, kernels, inner, selection):
    """Filter the padded block, removing each halo as its axis is processed."""
    def along(array, axis, order):
        filtered = ndi.correlate1d(array, kernels[axis][order], axis=axis, mode="reflect")
        return filtered[(slice(None),)*axis + (inner[axis],)]

    shape = tuple(s.stop - s.start for s in inner)
    count = math.prod(shape) if selection is None else np.count_nonzero(selection)
    h = np.empty((count, 3, 3))
    for dx in range(3):
        x = along(data, 0, dx)
        for dy in range(3-dx):
            dz = 2-dx-dy
            values = along(along(x, 1, dy), 2, dz)
            i, j = (0,)*dx + (1,)*dy + (2,)*dz
            h[:, i, j] = h[:, j, i] = values.ravel() if selection is None else values[selection]
    # Suppress local DC roundoff without letting a distant outlier set a
    # global cutoff for every derivative in the volume.
    local = data[inner].ravel() if selection is None else data[inner][selection]
    floor = 64*np.finfo(float).eps*np.abs(local)
    h[np.abs(h) < floor[:, None, None]] = 0
    return h


def _frangi(h, bright, gamma):
    """Scale-normalized 3D response with alpha = beta = 0.5."""
    # A bright tube must have negative trace, a dark tube positive trace.
    trace = np.trace(h, axis1=1, axis2=2)
    eligible = trace < 0 if bright else trace > 0
    score = np.zeros(len(h), np.float32)
    if not eligible.any():
        return score
    eig = np.linalg.eigvalsh(h[eligible])
    eig = np.take_along_axis(eig, np.argsort(np.abs(eig), axis=1), axis=1)
    keep = np.all(eig[:, 1:] < 0 if bright else eig[:, 1:] > 0, axis=1)
    # Reject a rank-one sheet and an ambiguous transverse sign. Sorting
    # opposite eigenvalues by magnitude alone is not invariant to inversion.
    tol = 64*np.finfo(float).eps*np.abs(eig[:, 2])
    keep &= np.abs(eig[:, 1]) > tol
    keep &= np.abs(eig[:, 0] + eig[:, 1]) > tol
    a, b, c = np.abs(eig[keep]).T
    # The ratios are bounded by one. Factor the second ratio to avoid b*c.
    plate = -np.expm1(-2*(b/c)**2)
    blob = np.exp(-2*(a/b)*(a/c))
    with np.errstate(over="ignore", divide="ignore"):
        contrast = -np.expm1(-.5*(np.hypot(np.hypot(a, b), c)/gamma)**2)
    score[np.flatnonzero(eligible)[keep]] = plate * blob * contrast
    return score


def _score_block(data, inner, sigmas, kernels, bright, gamma, selection):
    shape = tuple(s.stop - s.start for s in inner)
    if native is not None:
        roi = None if selection is None else np.ascontiguousarray(selection, dtype=np.uint8)
        return native.frangi_block(data, tuple(s.start for s in inner), shape,
                                   sigmas, bright, gamma, roi)
    scores = _frangi(_hessian(data, kernels, inner, selection), bright, gamma)
    if selection is None:
        return scores.reshape(shape)
    dense = np.zeros(shape, np.float32)
    dense[selection] = scores
    return dense


def _blocks(shape, block_shape, roi):
    if (np.shape(block_shape) != (3,)
            or any(isinstance(n, bool) or not isinstance(n, (int, np.integer))
                   or not 1 <= n <= 128 for n in block_shape)
            or math.prod(map(int, block_shape)) > 524_288):
        raise ValueError("use three integer block dimensions up to 128 and at most 524288 voxels")
    bounds = [slice(0, n) for n in shape]
    if roi is not None:
        for axis in range(3):
            nonzero = np.flatnonzero(roi.data.any(axis=tuple(i for i in range(3) if i != axis)))
            if not nonzero.size:
                raise ValueError("ROI must contain at least one voxel")
            bounds[axis] = slice(int(nonzero[0]), int(nonzero[-1])+1)
    starts = [range(s.start, s.stop, int(b)) for s, b in zip(bounds, block_shape)]
    if math.prod(map(len, starts)) > 65_536:
        raise ValueError("too many blocks, increase the block size or crop the input")
    return [tuple(slice(i, min(i+axis.step, axis.stop)) for i, axis in zip(start, starts))
            for start in product(*starts)]


def enhance(image, *, sigmas_mm, polarity, gamma, roi=None, block_shape=(64, 64, 64)):
    """Return response and winning sigma on the original, possibly anisotropic grid.

    Gamma is in source intensity units. An ROI limits the reported response,
    while filtering uses the original image across the entire ROI boundary.
    """
    if not isinstance(image, ImageVolume) or image.kind != "intensity" or min(image.shape) < 3:
        raise ValueError("a 3D intensity volume with at least 3 voxels per axis is required")
    if (roi is not None and (not isinstance(roi, ImageVolume) or roi.kind != "mask"
            or image.shape != roi.shape or not image.spatial.same(roi.spatial))):
        raise ValueError("an aligned binary ROI mask is required")
    if not isinstance(polarity, str) or polarity not in ("bright", "dark"):
        raise ValueError("polarity must be bright or dark")
    gamma = _number(gamma, "gamma")
    scales = _scales(sigmas_mm, image.spatial.spacing)
    if image.data.size > 128_000_000:
        raise ValueError("volume too large, crop the input")
    blocks = _blocks(image.shape, block_shape, roi)
    if roi is not None:
        blocks = [b for b in blocks if roi.data[b].any()]
    work = sum(math.prod(s.stop - s.start for s in b) for b in blocks)
    if work*len(scales) > 256_000_000:
        raise ValueError("reduce the ROI or number of scales")
    filters = [tuple(sigma/image.spatial.spacing) for sigma in scales]
    padded_work = 0
    for sigmas in filters:
        widths = [2*_radius(s) for s in sigmas]
        padded_work += sum(math.prod(min(n, s.stop-s.start+w)
                                     for s, n, w in zip(b, image.shape, widths)) for b in blocks)
    if padded_work > 1_500_000_000:
        raise ValueError("excessive filtering overlap, increase the block size or crop the input")

    low, high = float(image.data.min()), float(image.data.max())
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError("image intensities outside float64 range")
    # Subtract only a common baseline. Centering on the midrange would
    # discard small contrasts when one extreme is very far from the ROI.
    center = min(high, max(0., low))
    amplitude = max(high-center, center-low)
    source_hash = fingerprint(image)
    roi_hash = fingerprint(roi) if roi is not None else None
    response = np.zeros(image.shape, np.float32)
    scale = np.zeros(image.shape, np.float32)
    for sigma, sigmas in zip(scales, filters):
        if amplitude == 0:
            break
        halo = [_radius(s) for s in sigmas]
        kernels = [_kernels(s) for s in sigmas] if native is None else None
        normalized_gamma = min(max(gamma/amplitude, math.ulp(0.)), float(np.finfo(float).max))
        for block in blocks:
            outer = tuple(slice(max(0, b.start-r), min(n, b.stop+r))
                          for b, r, n in zip(block, halo, image.shape))
            inner = tuple(slice(b.start-o.start, b.stop-o.start) for b, o in zip(block, outer))
            data = np.array(image.data[outer], dtype=float, order="C", copy=True)
            data -= center
            data /= amplitude
            selection = None if roi is None else roi.data[block].astype(bool, copy=False)
            scores = _score_block(data, inner, sigmas, kernels, polarity == "bright",
                                  normalized_gamma, selection)
            best = response[block]
            # Strict improvement in ascending scale order breaks ties toward small sigma.
            update = scores > best
            best[update] = scores[update]
            scale[block][update] = sigma
    response = image.with_data(response)
    return Enhancement(response, image.with_data(scale), scales,
                       polarity, gamma, source_hash, roi_hash)


def _selection(low, high, seeds_lps_mm):
    low, high = _number(low, "low"), _number(high, "high")
    if not float(np.finfo(np.float32).tiny) <= low <= high <= 1:
        raise ValueError("require 0 < low <= high <= 1 within the float32 response range")
    if seeds_lps_mm is not None:
        points = np.asarray(seeds_lps_mm)
        if (points.ndim != 2 or points.shape[1] != 3 or not 1 <= len(points) <= 1024
                or points.dtype.kind not in "iuf" or not np.isfinite(points).all()
                or any(isinstance(x, (bool, np.bool_)) for p in seeds_lps_mm for x in p)):
            raise ValueError("supply one to 1024 finite LPS seed triples")
        points = points.astype(float)
        if not np.isfinite(points).all():
            raise ValueError("LPS coordinates outside float64 range")
        seeds_lps_mm = points.tolist()
    return low, high, seeds_lps_mm


def _seed_indices(image, seeds):
    if seeds is None:
        return None
    points = image.spatial.index(seeds)
    hi = np.asarray(image.shape)-1
    tol = 64*np.finfo(float).eps*max(image.shape)
    if (not np.isfinite(points).all() or np.any(points < -.5-tol)
            or np.any(points >= hi+.5-tol)):
        raise ValueError("seed outside source grid")
    # Match the linked MPR label sampler at exact half-voxel positions.
    return nearest_label_indices(np.clip(points, 0, hi), hi, tol)


def _candidate_mask(data, low, high, indices):
    if native is not None and data.dtype == np.float32:
        # Imported ZYX storage is C contiguous after an axis reversal.
        # Reverse the seed indices and restore the original XYZ mask view.
        reverse = data.flags.f_contiguous and not data.flags.c_contiguous
        if reverse:
            data = data.T
            if indices is not None:
                indices = indices[:, ::-1]
        data = np.require(data, requirements=["C", "A"])
        seeds = None if indices is None else indices.tolist()
        candidate = native.candidate_mask(data, low, high, seeds)
        return candidate.T if reverse else candidate

    neighbors = ndi.generate_binary_structure(3, 1)
    support = data >= np.float32(low)
    if indices is not None:
        at = tuple(indices.T)
        if not support[at].all():
            raise ValueError("seed outside low-threshold support")
        markers = np.zeros(data.shape, bool)
        markers[at] = True
        support = ndi.binary_propagation(markers, structure=neighbors, mask=support)
    strong = support & (data >= np.float32(high))
    candidate = ndi.binary_propagation(strong, structure=neighbors, mask=support)
    if indices is not None and not candidate[at].all():
        raise ValueError("each seed must connect to a high-threshold voxel")
    return candidate


def candidate_mask(result, *, low, high, seeds_lps_mm=None):
    """Keep low-threshold components containing a strong voxel and optionally a seed."""
    low, high, seeds = _selection(low, high, seeds_lps_mm)
    image = result.response
    indices = _seed_indices(image, seeds)
    return image.with_data(_candidate_mask(image.data, low, high, indices), "mask")
