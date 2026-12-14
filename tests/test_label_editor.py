"""Exact native geometry, guarded edits, undo/redo and proposal replay."""
import copy
import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.label_editor import LabelSession,fingerprint,replay,save_proposal,verify_proposal


def source(dtype=np.uint64):
    a=np.zeros((7,7,7),dtype=dtype)
    a[3,3,3]=2
    return ImageVolume(a,Spatial([10,20,30],[.5,1.,2.],np.diag([-1.,1.,1.])),"label")


def test_physical_brush_preserves_other_labels_and_uint64():
    original=source()
    c=original.spatial.world([3,3,3]).tolist()
    big=2**63+7
    session=LabelSession(original,[0,2,big])
    event=session.brush(c,1.,0,big)
    a=session.volume().data
    assert event["changed_voxels"]==6
    assert a.dtype==np.uint64 and a[3,3,3]==2
    assert np.count_nonzero(a==np.uint64(big))==6
    assert a[3,3,2]==0 and original.data.sum()==2
    assert event["to"]==str(big)
    assert fingerprint(original)==session.report()["source_sha256"]


def test_undo_redo_and_branching_replay(tmp_path):
    original=source()
    c=original.spatial.world([3,3,3]).tolist()
    s=LabelSession(original,[0,1,2,3])
    s.brush(c,1.,0,1)
    first=s.volume().data
    s.brush(c,1.,1,3)
    second=s.volume().data
    s.undo()
    np.testing.assert_array_equal(s.volume().data,first)
    s.undo()
    np.testing.assert_array_equal(s.volume().data,original.data)
    s.redo()
    np.testing.assert_array_equal(s.volume().data,first)
    s.redo()
    np.testing.assert_array_equal(s.volume().data,second)
    s.undo()
    s.brush(c,1.,1,2)
    assert not s.can_redo
    report=s.report()
    assert report["cumulative_brush_voxel_edits"]==18
    assert report["net_changed_voxels"]==6
    assert report["status"]=="UNREVIEWED_EDIT_PROPOSAL"
    assert replay(original,report).report()==report
    p=tmp_path/"proposal.npz"
    save_proposal(s,p)
    assert verify_proposal(original,p).report()==report
    with pytest.raises(ValueError):
        save_proposal(s,p)


def test_failed_operations_are_atomic_and_budget_is_cumulative():
    original=source()
    c=original.spatial.world([3,3,3]).tolist()
    s=LabelSession(original,[0,1,2],max_edits=6)
    s.brush(c,1.,0,1)
    s.undo()
    before=s.report()
    for action in (lambda:s.brush(c,1.,0,1),lambda:s.brush(c,1.,3,1),
                   lambda:s.brush(c,1.,2,2),lambda:s.undo(),
                   lambda:s.brush([0,0,0],1.,0,1)):
        with pytest.raises(ValueError):
            action()
        assert s.report()==before
    assert s.can_redo
    s.redo()
    assert s.report()["net_changed_voxels"]==6


def test_source_and_receipt_tampering_rejected(tmp_path):
    original=source()
    s=LabelSession(original,[0,1,2])
    s.brush(original.spatial.world([3,3,3]).tolist(),1.,0,1)
    report=s.report()
    for field in ("source_sha256","result_sha256","net_changed_voxels"):
        bad=copy.deepcopy(report);bad[field]="changed"
        with pytest.raises(ValueError): replay(original,bad)
    bad=copy.deepcopy(report);bad["events"][0]["changed_voxels"]=8
    with pytest.raises(ValueError): replay(original,bad)
    p=tmp_path/"p.npz";save_proposal(s,p)
    with np.load(p,allow_pickle=False) as z:
        items={k:z[k] for k in z.files}
    items["data"][0,0,0]=1
    np.savez_compressed(p,**items)
    with pytest.raises(ValueError): verify_proposal(original,p)


def test_boundary_and_no_net_proposal(tmp_path):
    original=source()
    s=LabelSession(original,[0,1,2])
    e=s.brush(original.spatial.world([0,0,0]).tolist(),1.,0,1)
    assert e["clipped_at_voxel_centers"]
    s.undo()
    with pytest.raises(ValueError): save_proposal(s,tmp_path/"empty.npz")
    assert not (tmp_path/"empty.npz").exists()


@pytest.mark.parametrize("allowed",[[0,1],[0,2,256],[0,2,True],[0,2,2]])
def test_reject_invalid_label_dictionary(allowed):
    with pytest.raises(ValueError):
        LabelSession(source(np.uint8),allowed)


def test_receipt_is_detached_and_source_geometry_pinned():
    original=source()
    s=LabelSession(original,[0,1,2])
    s.brush(original.spatial.world([3,3,3]).tolist(),1.,0,1)
    report=s.report()
    report["events"][0]["center_lps_mm"][0]=0
    assert s.report()!=report
    different=ImageVolume(original.data,Spatial(),"label")
    with pytest.raises(ValueError): replay(different,s.report())


def test_returned_event_cannot_mutate_audit_and_resume_keeps_redo(tmp_path):
    original=source()
    c=original.spatial.world([3,3,3]).tolist()
    s=LabelSession(original,[0,1,2,3])
    event=s.brush(c,1.,0,1)
    event["center_lps_mm"][0]=0
    assert s.report()["events"][0]["center_lps_mm"]==c
    s.brush(c,1.,1,3)
    s.undo()
    p=tmp_path/"resume.npz"
    save_proposal(s,p)
    restored=verify_proposal(original,p)
    assert restored.can_redo and restored.report()==s.report()
    restored.redo()
    s.redo()
    assert restored.report()==s.report()


def test_cli_verify_proposal(tmp_path,capsys):
    import json
    from eonmedimage.io.volume import write_volume
    from eonmedimage.cli import main
    from eonmedimage.workbench import command
    original=source()
    src=tmp_path/"labels.npz"; p=tmp_path/"proposal.npz"
    write_volume(original,src)
    s=LabelSession(original,[0,1,2])
    s.brush(original.spatial.world([3,3,3]).tolist(),1.,0,1)
    save_proposal(s,p)
    args=command("Verify segmentation edit proposal",[str(src),str(p)])
    assert args[1:4]==["-m","eonmedimage","label-edit-verify"]
    assert main(args[3:])==0
    assert json.loads(capsys.readouterr().out)==s.report()
