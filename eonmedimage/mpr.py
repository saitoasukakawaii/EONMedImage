"""Physical-plane MPR on local scalar medical volumes (LPS millimetres)."""
import json
import math
from pathlib import Path

import numpy as np
from .backend import native
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from . import slab
from .core.image import ImageVolume
from .io.volume import read_volume

MAX_HALF_SAMPLES = 512
MAX_PIXELS = 3_200_000
VIEW_NAMES = ("axial", "coronal", "sagittal")


def finite_array(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf":
        raise ValueError(f"{name}: numeric array of shape {shape} required")
    a = a.astype(float)
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: finite values required")
    return a


def positive(value, name):
    return_value = finite_array(value, (), name).item()
    if return_value <= 0:
        raise ValueError(f"{name}: positive value required")
    return return_value


def rotation_basis(yaw_pitch_roll):
    """Active Rz(yaw) Ry(pitch) Rx(roll) about world LPS axes, in degrees."""
    angles = finite_array(yaw_pitch_roll, (3,), "yaw/pitch/roll")
    if np.any(np.abs(angles) > 360):
        raise ValueError("angles must lie in [-360, 360] degrees")
    return Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()


def _basis(basis):
    b = finite_array(basis, (3, 3), "LPS basis")
    if (not np.allclose(b.T @ b, np.eye(3), rtol=0, atol=1e-8)
            or not np.isclose(np.linalg.det(b), 1, rtol=0, atol=1e-8)):
        raise ValueError("right-handed orthonormal LPS basis required")
    return b


def reformat(image, center_lps_mm, *, half_width_mm, pixel_step_mm,
             basis_lps=np.eye(3), mode="orthogonal", overlay=None,
             projection="single", slab_thickness_mm=None, slab_step_mm=None):
    """Return [view,row,column] arrays and explicit pixel-to-LPS affines.

    Basis columns are physical unit vectors. Each view has square pixels.
    Affines take (column, row, signed normal offset in mm, 1).
    The shared center is the middle pixel in every view. The sampler is
    defined on the closed voxel-center box, not the half-voxel outer extent.
    For mip, minip and mean specify full slab thickness and maximum step
    in mm. Each view projects along its own signed normal.
    """
    if not isinstance(image, ImageVolume) or image.kind != "intensity":
        raise ValueError("intensity ImageVolume required")
    if overlay is not None and (not isinstance(overlay, ImageVolume)
            or overlay.kind not in ("label", "mask") or overlay.shape != image.shape
            or not overlay.spatial.same(image.spatial)):
        raise ValueError("overlay must be an aligned integer label or mask")
    center = finite_array(center_lps_mm, (3,), "LPS center")
    b = _basis(basis_lps)
    x, y, z = b.T
    if mode == "orthogonal":
        axes = [(x, y, z), (x, -z, y), (y, -z, -x)]
        names = VIEW_NAMES
    elif mode == "plane":
        axes, names = [(x, y, z)], ("plane",)
    else:
        raise ValueError("mode must be orthogonal or plane")
    width = positive(half_width_mm, "half width")
    step = positive(pixel_step_mm, "pixel step")
    ratio = width / step
    if not math.isfinite(ratio) or ratio > MAX_HALF_SAMPLES:
        raise ValueError("MPR half-width sample budget exceeded")
    n = max(1, math.ceil(ratio))
    side = 2*n+1
    shape = (len(axes), side, side)
    if math.prod(shape) > MAX_PIXELS:
        raise ValueError("MPR pixel budget exceeded")
    depths = slab.depth_grid(projection, slab_thickness_mm, slab_step_mm, math.prod(shape))
    off = np.arange(-n, n+1, dtype=float)*step
    if not np.isfinite(off).all():
        raise ValueError("nonfinite MPR offset")
    intensity = np.full(shape, np.nan)
    valid = np.zeros(shape, dtype=bool)
    affine = np.repeat(np.eye(4)[None], len(axes), axis=0)
    result = {"intensity": intensity, "valid": valid,
              "pixel_to_lps": affine, "center_lps_mm": center,
              "offset_mm": off, "view_names": np.asarray(names)}
    if overlay is not None:
        result["overlay"] = np.zeros(shape, dtype=overlay.data.dtype)
    for i, (u, v, normal) in enumerate(axes):
        affine[i,:3,:3] = np.column_stack((u*step, v*step, normal))
        affine[i,:3,3] = center+off[0]*(u+v)
    if not np.isfinite(affine).all():
        raise ValueError("nonfinite MPR coordinates")
    if depths is not None:
        rows = (side, 3)
        # Use the stored pixel vectors in the same order as the inspector.
        indices = np.arange(-n, n+1)
        views = ((center + indices[:, None]*a[:3,1], np.broadcast_to(a[:3,0], rows),
                  np.broadcast_to(a[:3,2], rows)) for a in affine)
        return slab.project(result, image, overlay, projection, depths, views, column_offsets=indices)
    # scipy.ndimage does not implement every floating-point storage type.
    samples_source = image.data
    if samples_source.dtype.kind == "f" and samples_source.dtype.itemsize not in (4,8):
        with np.errstate(over="ignore", invalid="ignore"):
            samples_source = samples_source.astype(np.float64)
        if not np.isfinite(samples_source).all():
            raise ValueError("intensity cannot be represented as finite float64")
    hi = np.asarray(image.shape)-1
    tol = 64*np.finfo(float).eps*max(1., float(np.max(hi)))
    for i, (u,v,_) in enumerate(axes):
        if native is not None and overlay is None:
            columns = center + off[:,None]*u
            samples, inside = native.scan(np.require(samples_source,requirements=["C","A"]),
                columns,np.broadcast_to(v,columns.shape),off,image.spatial.origin,
                np.linalg.inv(image.spatial.matrix),tol)
            intensity[i],valid[i] = samples.T,inside.T
            continue
        world = center+off[None,:,None]*u+off[:,None,None]*v
        ijk = image.spatial.index(world)
        if not np.isfinite(ijk).all():
            raise ValueError("nonfinite MPR coordinates")
        keep = np.all((ijk >= -tol) & (ijk <= hi+tol), axis=-1)
        valid[i] = keep
        coords = np.clip(ijk[keep], 0, hi)
        if len(coords):
            if native is not None:
                samples = native.linear(np.require(samples_source,requirements=["C","A"]),coords)
            else:
                samples = map_coordinates(samples_source,coords.T,order=1,output=np.float64,
                                          mode="nearest",prefilter=False)
            if not np.isfinite(samples).all():
                raise ValueError("nonfinite MPR intensity")
            intensity[i,keep] = samples
            if overlay is not None:
                nearest = slab.nearest_label_indices(coords, hi, tol)
                result["overlay"][i,keep] = overlay.data[tuple(nearest.T)]
    return result


def _pixel_ray(result, view, row, column):
    at = (view,row,column)
    if any(type(i) is not int or not 0 <= i < n
           for i,n in zip(at,result["valid"].shape)):
        raise ValueError("MPR pixel index outside grid")
    a = result["pixel_to_lps"][view]
    if "projection" not in result:
        return (a @ [column, row, 0., 1.])[:3], a[:3,2]
    mid = len(result["offset_mm"]) // 2
    point = result["center_lps_mm"] + (row-mid)*a[:3,1] + (column-mid)*a[:3,0]
    return point, a[:3,2]


def depth_profile(image, result, view, row, column):
    """Resample the inspected pixel in increasing signed depth order from its source."""
    if not isinstance(image, ImageVolume) or image.kind != "intensity":
        raise ValueError("intensity ImageVolume required")
    point, normal = _pixel_ray(result, view, row, column)
    depths = result.get("depth_offsets_mm", np.array([0.]))
    return slab.profile(image, point, normal, depths)


def pixel_info(result, view, row, column):
    at = (view, row, column)
    p, normal = _pixel_ray(result, view, row, column)
    valid = bool(result["valid"][at])
    label_valid = valid
    if "center_valid" in result and "peak_offset_mm" not in result:
        label_valid = bool(result["center_valid"][at])
    return {"lps_mm":p.tolist(), "valid":valid,
            "intensity":float(result["intensity"][at]) if valid else None,
            "label":str(int(result["overlay"][at])) if label_valid and "overlay" in result else None,
            **slab.projection_info(result, at, p, normal)}


def preview_rgb(result, view, low, high, *, label_id=None, crosshair=True):
    if type(view) is not int or not 0 <= view < len(result["view_names"]):
        raise ValueError("invalid MPR view")
    low,high = finite_array([low,high], (2,), "window")
    if not low < high or not math.isfinite(high-low):
        raise ValueError("finite increasing window required")
    val,valid = result["intensity"][view],result["valid"][view]
    gray = np.zeros(val.shape,np.uint8)
    gray[valid] = np.rint(255*((np.clip(val[valid],low,high)-low)/(high-low))).astype(np.uint8)
    rgb = np.repeat(gray[:,:,None],3,axis=2)
    rgb[~valid] = (90,28,68)
    if label_id is not None:
        mask = slab.label_mask(result, view, label_id)
        rgb[mask] = np.rint(.55*rgb[mask]+.45*np.array([0,230,255])).astype(np.uint8)
    if crosshair:
        mid = val.shape[0]//2
        ix = np.arange(val.shape[0])
        mark = np.abs(ix-mid)>3
        rgb[mid,mark & valid[mid,:]] = (255,230,0)
        rgb[mark & valid[:,mid],mid] = (255,230,0)
    return rgb


def _unique_pairs(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate MPR specification key")
    return result


def reformat_spec(spec_path, output_path):
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"),object_pairs_hook=_unique_pairs)
    required = {"image","center_lps_mm","half_width_mm","pixel_step_mm",
                "coordinate_system","units","reviewed"}
    optional = {"basis_lps", "mode", "overlay", "projection", "slab_thickness_mm", "slab_step_mm"}
    if (not isinstance(spec,dict) or not required <= set(spec) <= required|optional
            or spec["reviewed"] is not True
            or (spec["coordinate_system"],spec["units"]) != ("LPS","mm")):
        raise ValueError("explicit reviewed LPS/mm MPR specification required")
    out = Path(output_path)
    if out.suffix.lower() != ".npz" or out.exists() or out.is_symlink():
        raise ValueError("new NPZ output required")
    base = spec_path.parent
    image = read_volume(base/spec["image"])
    overlay = read_volume(base/spec["overlay"],"label") if "overlay" in spec else None
    result = reformat(image,spec["center_lps_mm"],half_width_mm=spec["half_width_mm"],
                      pixel_step_mm=spec["pixel_step_mm"],basis_lps=spec.get("basis_lps",np.eye(3)),
                      mode=spec.get("mode","orthogonal"),overlay=overlay,
                      projection=spec.get("projection","single"),
                      slab_thickness_mm=spec.get("slab_thickness_mm"),
                      slab_step_mm=spec.get("slab_step_mm"))
    meta = {"schema":"eonmedimage.multiplanar-reformat","version":1,
            "coordinate_system":"LPS","units":"mm","axis_order":["view","row","column"],
            "pixel_to_lps_input":["column","row","normal_offset_mm","one"],
            "shape":list(result["valid"].shape),"valid_pixels":int(result["valid"].sum()),
            "source_spatial":image.spatial.to_dict(),"source_shape_xyz":list(image.shape),
            "intensity_interpolation":"trilinear","overlay_interpolation":"nearest_voxel",
            "overlay_supplied":overlay is not None,"clinical_validation":False}
    meta.update(slab.projection_metadata(result))
    with out.open("xb") as f:
        np.savez_compressed(f,metadata=json.dumps(meta,allow_nan=False),**result)
    return meta
