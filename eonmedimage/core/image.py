"""Explicit xyz voxel indexing and LPS millimetres, including reflected axes."""
from dataclasses import dataclass, field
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
        if a.ndim != 3 or min(a.shape) < 1 or a.dtype.kind not in 'buif' or not np.isfinite(a).all():
            raise ValueError('finite scalar three-dimensional volume required')
        if self.kind not in ('intensity', 'label', 'mask'):
            raise ValueError('unknown image kind')
        if self.kind == 'mask' and not np.isin(a, [0, 1]).all():
            raise ValueError('binary mask required')
        if self.kind == 'label' and (a.dtype.kind not in 'bui' or (a < 0).any()):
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
