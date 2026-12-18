"""Reviewed local processing, medical exports and reuse in MPR and the label editor."""
import json

import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial, mpr, vessel_enhancement_io as io
from eonmedimage.cli import main
from eonmedimage.io.volume import read_volume, write_volume
from eonmedimage.label_editor import LabelSession, fingerprint


def _example(folder):
    grid = Spatial([8, -3, 18], [.4, .7, 1.6],
                   mpr.rotation_basis([20, -17, 5]) @ np.diag([-1, 1, 1]))
    x, y, z = np.ogrid[-11:12, -7:8, -5:6]
    data = np.rint(320*np.exp(-((.4*x)**2 + (.7*y)**2)/2) + 0*z).astype(np.int16)
    image = ImageVolume(data, grid)
    roi = image.with_data(np.broadcast_to(z >= -2, image.shape).astype(np.uint8), "mask")
    write_volume(image, folder/"image.npz")
    write_volume(roi, folder/"roi.npz")
    return dict(image="image.npz", roi="roi.npz", coordinate_system="LPS", units="mm",
                sigmas_mm=[1.5, .8, 1.], polarity="bright", gamma=30, low=.1, high=.35,
                seeds_lps_mm=[grid.world([11, 7, 5]).tolist()], reviewed=True)


def test_cli_candidate_is_an_aligned_editable_label(tmp_path, capsys):
    body = _example(tmp_path)
    spec, out = tmp_path/"spec.json", tmp_path/"out"
    spec.write_text(json.dumps(body), encoding="utf-8")
    args = ["vessel-enhance", str(spec), str(out)]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    raw = (out/"report.json").read_bytes()
    report = json.loads(raw)
    assert report["clinical_validation"] is False
    assert report["status"] == "UNREVIEWED_CANDIDATE"
    assert report["sigmas_mm"] == [.8, 1., 1.5]
    assert all(summary[k] == report[k] for k in summary)
    image = read_volume(tmp_path/"image.npz")
    roi = read_volume(tmp_path/"roi.npz", "mask")
    assert report["source_sha256"] == fingerprint(image)
    assert report["roi_sha256"] == fingerprint(roi)
    assert str(tmp_path) not in raw.decode()
    for artifact in report["artifacts"].values():
        vol = read_volume(out/artifact["file"], artifact["kind"])
        assert fingerprint(vol) == artifact["volume_sha256"]
        assert vol.spatial.same(image.spatial) and vol.shape == image.shape
        assert not vol.data[roi.data == 0].any()
    labels = read_volume(out/"candidate.npz", "label")
    assert labels.data.dtype == np.uint8 and labels.data[11, 7, 5] == 1
    assert report["candidate_voxels"] == int(labels.data.sum())
    expected = report["candidate_voxels"]*.4*.7*1.6
    assert report["candidate_volume_mm3"] == pytest.approx(expected)
    LabelSession(labels, [0, 1, 2, 3, 4, 5])
    data = mpr.reformat(image, body["seeds_lps_mm"][0], overlay=labels, half_width_mm=2,
                        pixel_step_mm=.5, projection="mip", slab_thickness_mm=2, slab_step_mm=.5)
    assert mpr.pixel_info(data, 0, 4, 4)["label"] == "1"
    assert main(args) == 2 and (out/"report.json").read_bytes() == raw


@pytest.mark.parametrize("fmt,ext", [("nifti", ".nii.gz"), ("nrrd", ".nrrd"), ("mha", ".mha")])
def test_unicode_medical_input_and_checked_output(tmp_path, fmt, ext):
    pytest.importorskip("SimpleITK")
    folder = tmp_path/"医学影像"
    folder.mkdir()
    body = _example(folder)
    del body["roi"]
    source = folder/("亮管"+ext)
    write_volume(read_volume(folder/"image.npz"), source)
    assert source.is_file()
    body.update(image=source.name, extra_format=fmt)
    spec, out = folder/"条件.json", folder/"结果"
    spec.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    report = io.run_spec(spec, out)
    for name, item in report["artifacts"].items():
        audit = item["medical_copy"]["roundtrip"]
        assert audit["exact_voxel_values"] and audit["max_physical_probe_error_mm"] <= .001
        np.testing.assert_array_equal(read_volume(out/(name+ext), item["kind"]).data,
                                      read_volume(out/item["file"], item["kind"]).data)


def test_failed_medical_roundtrip_does_not_publish_partial_files(tmp_path, monkeypatch):
    body = _example(tmp_path)
    body.update(extra_format="nrrd")
    spec = tmp_path/"spec.json"
    spec.write_text(json.dumps(body), encoding="utf-8")
    before = set(tmp_path.iterdir())
    def write_corrupt(volume, path):
        if path.suffix == ".npz":
            return write_volume(volume, path)
        # A backend that preserved the shape but changed the voxel values.
        with path.open("wb") as f:
            np.savez(f, data=np.zeros_like(volume.data))
    def read_corrupt(path, kind="intensity"):
        if path.suffix == ".npz":
            return read_volume(path, kind)
        with np.load(path, allow_pickle=False) as data:
            return ImageVolume(data["data"], read_volume(tmp_path/"image.npz").spatial, kind)
    monkeypatch.setattr(io, "write_volume", write_corrupt)
    monkeypatch.setattr(io, "read_volume", read_corrupt)
    with pytest.raises(ValueError, match="voxel"):
        io.run_spec(spec, tmp_path/"out")
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("change", [
    dict(reviewed=1), dict(coordinate_system="RAS"), dict(units="cm"),
    dict(extra_format="bad"), dict(unexpected=1), dict(seeds_lps_mm=[]), dict(roi=""),
])
def test_invalid_specs_do_not_create_an_output(tmp_path, change):
    body = _example(tmp_path)
    body.update(change)
    spec = tmp_path/"spec.json"
    out = tmp_path/"out"
    spec.write_text(json.dumps(body), encoding="utf-8")
    assert main(["vessel-enhance", str(spec), str(out)]) == 2
    assert not out.exists()
    spec.write_text('{"low": 0.9, "low": 0.2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        io.run_spec(spec, out)
