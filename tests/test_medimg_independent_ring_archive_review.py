import hashlib

from zipfile import ZipFile

import numpy as np
import pytest

pytest.importorskip("h5py")

from scripts.verify_retained_ring_archives import ARMS, checked_zip, close, derivatives


def test_quadratic_derivative_uses_actual_representable_pressure():
    p = np.array([123456.1234, .126])
    J = np.array([[2., -.25], [.13, 4.]])
    Q = np.array([.1, .2])
    samples = {}
    for name, delta in ARMS.items():
        command = p + delta
        x = command-p
        samples[name] = (command, Q+J@x+np.array([x[0]**2, x[1]**2])*3)
    for half in (False, True):
        np.testing.assert_allclose(derivatives(samples,half), J, rtol=1e-12, atol=1e-12)


def test_unresolved_perturbation_rejected():
    p = np.array([1e20, 1.])
    samples = {k:(p+delta, np.zeros(2)) for k,delta in ARMS.items()}
    with pytest.raises(ValueError,match="unresolved"):
        derivatives(samples,True)


def test_archive_hash_rejects_wrong_bytes(tmp_path):
    path=tmp_path/"archive.zip"
    with ZipFile(path,"w") as z:z.writestr("receipt.json","{}")
    expected=hashlib.sha256(path.read_bytes()).hexdigest()
    with checked_zip(path,expected) as z:assert z.read("receipt.json")==b"{}"
    path.write_bytes(path.read_bytes()+b"changed")
    with pytest.raises(ValueError,match="archive SHA-256 mismatch"):
        checked_zip(path,expected)


def test_duplicate_zip_members_fail_even_with_matching_hash(tmp_path):
    path=tmp_path/"archive.zip"
    with pytest.warns(UserWarning,match="Duplicate name"):
        with ZipFile(path,"w") as z:
            z.writestr("receipt.json","{}")
            z.writestr("receipt.json","[]")
    with pytest.raises(ValueError,match="invalid archive inventory"):
        checked_zip(path,hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("a,b", [([np.nan],[0.]),([1.,2.],[1.]),([np.inf],[np.inf])])
def test_nonfinite_and_mismatched_shapes_rejected(a,b):
    with pytest.raises(ValueError,match="comparison"):
        close(a,b,0.,1e-9,"comparison")
