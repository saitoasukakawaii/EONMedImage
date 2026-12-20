"""Explicit xyz voxel indexing and LPS millimetres, including reflected axes."""
from dataclasses import dataclass, field
import hashlib
import json

import numpy as np


def _readonly(a, shape=None):
    a = np.array(a, dtype=float, copy=True)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError('invalid finite geometry array')
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class Spatial:
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    spacing: np.ndarray = field(default_factory=lambda: np.ones(3))
    direction: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self):
        o, s, d = (_readonly(self.origin, (3,)), _readonly(self.spacing, (3,)),
                   _readonly(self.direction, (3, 3)))
        if np.any(s <= 0) or not np.allclose(d.T @ d, np.eye(3), atol=1e-6, rtol=0):
            raise ValueError('positive spacing and orthonormal direction required; shear unsupported')
        for k, v in [('origin', o), ('spacing', s), ('direction', d)]:
            object.__setattr__(self, k, v)

    @property
    def matrix(self):
        return self.direction @ np.diag(self.spacing)

    @property
    def affine(self):
        a = np.eye(4)
        a[:3, :3], a[:3, 3] = self.matrix, self.origin
        return a

    def world(self, index):
        return np.asarray(index, float) @ self.matrix.T + self.origin

    def index(self, world):
        return (np.asarray(world, float) - self.origin) @ np.linalg.inv(self.matrix).T

    def same(self, other):
        return isinstance(other, Spatial) and np.allclose(self.affine, other.affine, rtol=0, atol=1e-6)

    def to_dict(self):
        return {'coordinate_system': 'LPS', 'units': 'mm', 'axis_order': 'xyz',
                'origin': self.origin.tolist(), 'spacing': self.spacing.tolist(),
                'direction': self.direction.tolist()}

    @classmethod
    def from_dict(cls, data):
        if (data.get('coordinate_system'), data.get('units'), data.get('axis_order')) != ('LPS','mm','xyz'):
            raise ValueError('unsupported spatial convention')
        return cls(data['origin'], data['spacing'], data['direction'])


@dataclass(frozen=True, eq=False)
class ImageVolume:
    data: np.ndarray
    spatial: Spatial = field(default_factory=Spatial)
    kind: str = 'intensity'

    def __post_init__(self):
        a = np.array(self.data, copy=True)
        if (a.ndim != 3 or min(a.shape) < 1 or a.dtype.kind not in 'buif'
                or (a.dtype.kind == 'f' and not np.isfinite(a).all())):
            raise ValueError('finite scalar three-dimensional volume required')
        if self.kind not in ('intensity', 'label', 'mask'):
            raise ValueError('unknown image kind')
        if self.kind == 'mask' and a.dtype.kind != 'b' and not np.isin(a, [0, 1]).all():
            raise ValueError('binary mask required')
        if self.kind == 'label' and (a.dtype.kind not in 'bui' or (a.dtype.kind == 'i' and a.min() < 0)):
            raise ValueError('nonnegative integer labels required')
        if not isinstance(self.spatial, Spatial):
            raise TypeError('Spatial required')
        a.setflags(write=False)
        object.__setattr__(self, 'data', a)

    @property
    def shape(self):
        return self.data.shape

    def with_data(self, data, kind=None):
        return ImageVolume(data, self.spatial, kind or self.kind)


def _hash_xyz(digest, data):
    """Stream xyz voxels in C order with at most 1 MiB of array scratch."""
    if data.flags.c_contiguous:
        digest.update(memoryview(data).cast("B"))
        return
    capacity = (1 << 20) // data.itemsize
    nx, ny, nz = data.shape
    planes = capacity // (ny*nz)
    if data.flags.f_contiguous and 0 < planes < nx:
        # SimpleITK imports often have a large stride along z. Copy short z
        # strips into consecutive yz planes to reuse nearby source voxels.
        buffer = np.empty((planes, ny, nz), data.dtype)
        for x in range(0, nx, planes):
            src = data[x:x+planes]
            dst = buffer[:len(src)]
            for z in range(0, nz, 16):
                dst[:, :, z:z+16] = src[:, :, z:z+16]
            digest.update(memoryview(dst).cast("B"))
    else:
        # Also handles arbitrary strides and oversized yz planes.
        with np.nditer(data, order="C", flags=["buffered", "external_loop"],
                       op_flags=["readonly", "contig"], buffersize=capacity) as chunks:
            for chunk in chunks:
                digest.update(memoryview(chunk).cast("B"))


def fingerprint(volume):
    """SHA-256 of geometry, kind, original dtype and xyz voxels in C order."""
    data = volume.data
    meta = {"shape": list(data.shape), "dtype": data.dtype.str, "kind": volume.kind,
            "spatial": volume.spatial.to_dict()}
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode("utf-8"))
    _hash_xyz(digest, data)
    return digest.hexdigest()


def nearest_label_indices(coords, hi, tol):
    """Round clipped continuous voxel indices, resolving half-voxel ties upward."""
    fraction, base = np.modf(coords)
    fraction[np.abs(fraction - .5) <= min(tol, 1e-8)] = .5
    nearest = base.astype(np.intp)
    nearest += fraction >= .5
    return np.minimum(nearest, hi, out=nearest)
