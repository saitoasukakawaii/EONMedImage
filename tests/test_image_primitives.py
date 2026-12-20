"""Stable image identities, shared label sampling and core import boundaries."""
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume, Spatial, fingerprint, nearest_label_indices


def _legacy_digest(volume):
    data = np.ascontiguousarray(volume.data)
    header = dict(shape=list(data.shape), dtype=data.dtype.str, kind=volume.kind,
                  spatial=volume.spatial.to_dict())
    digest = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode())
    digest.update(memoryview(data).cast("B"))
    return digest.hexdigest()


@pytest.mark.parametrize("dtype", ["<u8", ">u8", "i2", "f2", ">f4", "bool"])
def test_fingerprint_preserves_original_bytes_and_xyz_order(dtype):
    x = np.arange(19*71*103, dtype=np.uint64).reshape(19, 71, 103)
    if dtype.endswith("u8"):
        x += np.uint64(2**63)
    else:
        x %= 251
    x = x.astype(dtype)
    spatial = Spatial([10, 20, -2], [.4, 1.25, 2], np.diag([1, -1, 1]))
    for data in (x, x.T, x.transpose(1, 0, 2)):
        volume = ImageVolume(data, spatial)
        assert fingerprint(volume) == _legacy_digest(volume)
        assert fingerprint(volume) == fingerprint(ImageVolume(data.copy(order="F"), spatial))


def test_compatibility_and_metadata_identity():
    from eonmedimage import label_editor, slab
    assert label_editor.fingerprint is fingerprint
    assert slab.nearest_label_indices is nearest_label_indices
    data = np.arange(1, 7, dtype="<u8").reshape(1, 2, 3)
    digest = fingerprint(ImageVolume(data, kind="label"))
    assert digest == "175f922b65b4012248b4c7b194cd26a33ca55250e61b5b1b3539c8deeff18a01"
    assert digest != fingerprint(ImageVolume(data))
    assert digest != fingerprint(ImageVolume(data.astype(">u8"), kind="label"))
    assert digest != fingerprint(ImageVolume(data, Spatial(origin=[1, 0, 0]), "label"))


@pytest.mark.parametrize("shape", [(201, 181, 61), (769, 725, 3)])
def test_fortran_volume_is_hashed_in_bounded_c_order_chunks(monkeypatch, shape):
    image = ImageVolume(np.arange(np.prod(shape), dtype=np.uint16).reshape(shape).T)
    assert image.data.flags.f_contiguous
    expected = _legacy_digest(image)
    sizes = []
    sha256 = hashlib.sha256

    class RecordingHash:
        def __init__(self, data):
            self.digest = sha256(data)

        def update(self, data):
            sizes.append(data.nbytes)
            self.digest.update(data)

        def hexdigest(self):
            return self.digest.hexdigest()

    monkeypatch.setattr(hashlib, "sha256", RecordingHash)
    assert fingerprint(image) == expected
    assert sum(sizes) == image.data.nbytes and max(sizes) <= 1 << 20


def test_half_voxel_ties_and_upper_boundary():
    points = np.array([[.5 - 1e-14, .5 + 1e-14, 2.], [.5 - 1e-6, .5, 1.5]])
    nearest = nearest_label_indices(points, np.array([1, 1, 2]), 1e-12)
    np.testing.assert_array_equal(nearest, [[1, 1, 2], [0, 1, 2]])


def test_metadata_helpers_do_not_pull_in_editor_geometry_or_native_backend():
    subprocess.run([sys.executable, "-c", """
import sys
from eonmedimage.io import volume_exchange
from eonmedimage.exchange.bundle import digest, dump_json
from eonmedimage.preprocessing import crop, gaussian
for name in ("label_editor", "backend", "slab", "reconstruction"):
    assert "eonmedimage." + name not in sys.modules, name
"""], check=True)
