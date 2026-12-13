import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.ai_pipeline.thin_instances import plan_detail_rois, detail_input, score_instances


def test_physical_detail_roi_and_budget():
    a = np.zeros((9,9,9),bool)
    a[0,3,4] = True
    a[6,6,6] = True
    spatial = Spatial([20,30,40],[1.,2.,3.],np.diag([-1,1,1]))
    mask = ImageVolume(a,spatial,"mask")
    im = mask.with_data(a.astype(float),"intensity")
    kw = dict(margin_mm=2., max_voxels=1000, max_instances=8,
              max_roi_voxels=1000,max_total_roi_voxels=1000)
    plan = plan_detail_rois(mask,**kw)
    assert plan["component_count"] == 2
    assert plan["regions"][0]["start_xyz"] == [0,2,3]
    assert plan["regions"][0]["margin_clipped_at_source_faces"] == [[0,0]]
    fine, receipt = detail_input(im,mask,1,spacing_mm=[.5,1.,1.5],**kw)
    assert fine.spatial.origin.tolist() == spatial.world([0,2,3]).tolist()
    assert receipt["fine_shape_xyz"] == list(fine.shape)
    with pytest.raises(ValueError,match="budget"):
        plan_detail_rois(mask,**{**kw,"max_total_roi_voxels":1})


def test_tear_instance_split_and_empty():
    ref = np.zeros((9,9,9),bool)
    ref[1:6,2,2] = True
    pred = ref.copy()
    pred[3,2,2] = False
    pred[7,7,7] = True
    sp = Spatial(spacing=[2.,1.,1.])
    a,b = ImageVolume(pred,sp,"mask"), ImageVolume(ref,sp,"mask")
    kw = dict(reference_exhaustive=True,min_iou=.3,max_centroid_distance_mm=10.,
              max_voxels=1000,max_instances=8)
    r = score_instances(a,b,**kw)
    assert (r["true_positive"],r["false_positive"],r["false_negative"]) == (1,2,0)
    assert r["reference_components_with_split_overlap"] == [1]
    assert r["matches"][0]["centroid_distance_mm"] == 3.
    assert r["reference_instances"][0]["volume_mm3"] == 10.
    empty = a.with_data(np.zeros(a.shape,bool))
    r = score_instances(empty,empty,**kw)
    assert r["f1"] is None and r["precision"] is None and r["recall"] is None
    with pytest.raises(ValueError,match="exhaustive"):
        score_instances(a,b,**{**kw,"reference_exhaustive":False})


def test_partial_pseudo_preserves_observed_and_exhaustive_classes():
    torch = pytest.importorskip("torch")
    from eonmedimage.ai_pipeline.partial_pseudo import pseudo_loss
    student = torch.zeros(1,4,1,1,5,requires_grad=True)
    teacher = torch.zeros_like(student,requires_grad=True)
    with torch.no_grad():
        teacher[0,2,0,0,0] = 10  # allowed unknown
        teacher[0,2,0,0,1] = 10  # exact observed TL -> excluded
        teacher[0,1,0,0,2] = 10  # exhaustive TL -> excluded
        teacher[0,0,0,0,3] = 10  # background -> excluded
        teacher[0,3,0,0,4] = .1 # insufficient confidence
    target = torch.tensor([[[[0,1,0,0,0]]]])
    exhaustive = torch.tensor([[True,True,False,False]])
    loss,r = pseudo_loss(student,teacher,target,exhaustive,thresholds=[.9,.9,.9],
                         min_margin=.1,consistency_weight=1.,dice_weight=0.)
    loss.backward()
    assert r["accepted_voxels"] == 1 and r["accepted_by_class"]["2"] == 1
    assert teacher.grad is None and torch.isfinite(student.grad).all()
    assert student.grad[0,2,0,0,0] < 0
