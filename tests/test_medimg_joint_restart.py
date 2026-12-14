"""Manufactured tests for detached joint candidate acceptance gates."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from eonmedimage.exchange.joint_restart import (
    audit_inventory, bind_accepted_source, domain_inventory)


def source():
    return {"source_inputs":{"fixture.json":"source-hash"},
            "accepted_generation":"step1", "generation_files":{"state.h5":"hash"},
            "segment_files":{"ledger.jsonl":"ledger-hash"}, "dt_s":.00625, "ranks":1}


def test_source_identity_rejects_same_time_different_generation():
    a = source()
    bind_accepted_source(a, deepcopy(a), time_s=.00625)
    for key in ("source_inputs", "accepted_generation", "generation_files", "segment_files"):
        b = deepcopy(a)
        b[key] = "different"
        with pytest.raises(ValueError, match=key):
            bind_accepted_source(a,b,time_s=.00625)
    with pytest.raises(ValueError, match="clock"):
        bind_accepted_source(a,a,time_s=.0125)


@pytest.mark.parametrize("scale", [1e-12, 1., 1e12])
def test_conservative_domains_and_orientation(scale):
    base = domain_inventory(scale*np.array([2.,3.,4.]), scale*np.array([2.,3.]),
                            .4, scale*np.array([-6.,12.]))
    assert base == pytest.approx({"0D":9*scale,"1D":2*scale,"3D":3*scale})
    candidate = domain_inventory(scale*np.array([3.,2.,4.]), scale*np.array([1.,4.]),
                                 .4, scale*np.array([-12.,6.]))
    out = audit_inventory(base,candidate)
    assert out["separate_and_combined_inventory_preserved"]
    assert abs(out["total_defect_m3"]) <= out["total_budget_m3"]


def test_equal_total_does_not_authorize_cross_domain_transfer():
    a = {"0D":1.,"1D":2.,"3D":3.}
    b = {"0D":1.1,"1D":1.9,"3D":3.}
    assert sum(a.values()) == pytest.approx(sum(b.values()))
    with pytest.raises(ValueError, match="separate domain inventory changed: 0D"):
        audit_inventory(a,b)


@pytest.mark.parametrize("storage,area,dx,det", [
    ([1.,0.,2.],[1.,1.],1.,[1.]),
    ([1.,1.,2.],[1.,np.nan],1.,[1.]),
    ([1.,1.,2.],[1.,1.],0.,[1.]),
    ([1.,1.,2.],[1.,1.],1.,[0.]),
    ([1.,1.,2.],[1.,1.],1.,[np.inf]),
])
def test_invalid_physical_inventory(storage,area,dx,det):
    with pytest.raises(ValueError):
        domain_inventory(storage,area,dx,det)


def test_finite_volume_tolerance_is_domain_specific():
    a = {"0D":1.,"1D":2.,"3D":3.}
    b = {**a,"3D":3.+1e-12}
    assert audit_inventory(a,b)["separate_and_combined_inventory_preserved"]
    with pytest.raises(ValueError, match="3D"):
        audit_inventory(a,{**a,"3D":3.+1e-10})
    with pytest.raises(ValueError, match="1D"):
        audit_inventory(a,{**a,"1D":2.+1e-10})


def test_cap_incompatible_arm_cannot_supply_candidate_arrays(tmp_path):
    # Load the audit CLI from the repository rather than launching a solver.
    scripts = Path(__file__).resolve().parents[1]/"scripts"
    sys.path.insert(0,str(scripts))
    try:
        spec = importlib.util.spec_from_file_location("joint_audit_test", scripts/"active_joint_restart_audit.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cases = {s+"_"+a:{"state":"INCOMPATIBLE_FLUX_AND_DIVERGENCE_TARGET",
                          "reason":"incompatible velocity constraints"}
                 for s in ("full","half") for a in ("plus","minus")}
        report = {"cases":cases,"compatible_arms":0}
        archive = tmp_path/"arms.npz"
        np.savez(archive)
        with np.load(archive,allow_pickle=False) as data:
            assert mod.verify_cap_candidates(report,data) == set()
        np.savez(archive,full_plus_physical=np.zeros((1,10)))
        with np.load(archive,allow_pickle=False) as data:
            with pytest.raises(ValueError,match="arms/operands mismatch"):
                mod.verify_cap_candidates(report,data)
        cases["full_plus"] = {"state":"FLUX_KINEMATIC_CORRECTION_COMPUTED"}
        report["compatible_arms"] = 1
        np.savez(archive,full_plus_physical=np.zeros((1,10)),
                 full_plus_solid_displacement=np.zeros((1,3)))
        with np.load(archive,allow_pickle=False) as data:
            assert mod.verify_cap_candidates(report,data) == {"full_plus"}
    finally:
        sys.path.remove(str(scripts))
