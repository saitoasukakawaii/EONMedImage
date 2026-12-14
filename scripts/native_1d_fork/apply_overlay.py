"""Apply the bounded MEDIMG-136A research API to the exact pinned 1D sources.

Run AFTER the reviewed Coupling cardio1d-state overlay. Never edit a user's
installed library or accept a different source revision.
"""
import argparse
from pathlib import Path
import subprocess

PIN = "7b446c23290821bd0c92e03e1230971c8901f780"
DECL = """    // Research-only fork: current single elastic arterial FV fields, fixed end cells.
    // Historical predictor/terminal and diagnostic snapshots are intentionally retained.
    std::unique_ptr<CoupledNetwork> forkInteriorElasticState(
        std::span<const double> area, std::span<const double> flow) const;
"""
IMPL = """std::unique_ptr<CoupledNetwork> CoupledNetwork::forkInteriorElasticState(
        std::span<const double> area, std::span<const double> flow) const {
    if (hasTrial()) throw std::logic_error("fork requires committed state");
    const auto& src=*impl;
    if (src.clock.step==0 || src.plan->view().size()!=1 || src.ports.size()!=2)
        throw std::invalid_argument("reviewed accepted single-vessel two-port state required");
    const auto& old=*src.plan->view()[0];
    if (old.isVein() || old.visco || old.pressurization || old.trackC0D ||
        old.tree || old.M<4 || area.size()!=old.Aold.size() || flow.size()!=area.size())
        throw std::invalid_argument("unsupported elastic interior fork");
    if (area.front()!=old.Aold.front() || area.back()!=old.Aold.back() ||
        flow.front()!=old.Qold.front() || flow.back()!=old.Qold.back())
        throw std::invalid_argument("terminal adjacent fields must remain fixed");
    auto out=cloneCommitted();
    auto& dst=*out->impl;
    auto& v=*dst.plan->view()[0];
    double maxSpeed=0.;
    for (std::size_t j=0;j<area.size();++j) {
        if (!std::isfinite(area[j]) || area[j]<=0. || !std::isfinite(flow[j]))
            throw std::invalid_argument("invalid fork FV field");
        const double u=flow[j]/area[j];
        const double c=v.getWaveSpeed(area[j],v.A0[j],v.beta[j],v.rho);
        const double speed=std::abs(u)+c;
        if (!std::isfinite(speed) || !(c>0.) || std::abs(u)>=c)
            throw std::invalid_argument("fork requires subcritical finite cells");
        v.Aold[j]=area[j]; v.Qold[j]=flow[j]; v.U[j]=u; v.c[j]=c;
        maxSpeed=std::max(maxSpeed,speed);
    }
    v.maxCharacteristicSpeed=maxSpeed; v.badCell=-1;
    // P/WSS are lazy diagnostics, not current constitutive caches. The
    // slopes, half-step predictors and terminal stars belong to the last
    // accepted substep; the next trial reconstructs/solves them before use.
    // Do not synthesize a fictitious previous step or modify clock/history.
    const double volume=dst.currentVolume();
    const double budget=64*std::numeric_limits<double>::epsilon()*src.acceptedVolume;
    if (std::abs(volume-src.acceptedVolume)>budget)
        throw std::invalid_argument("fork must preserve separate 1D inventory");
    dst.acceptedVolume=volume; dst.acceptedDt=dst.limit();
    dst.plan->validateState(dst.clock);
    return out;
}

"""


def replace_once(text, marker, replacement):
    if text.count(marker) != 1:
        raise ValueError("pinned overlay anchor missing or duplicated")
    return text.replace(marker, replacement, 1)


def apply(root):
    root=Path(root).resolve()
    head=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if head != PIN:
        raise ValueError("wrong pinned EONCardio1D revision")
    h=root/"include/eoncardio1d/CoupledNetwork.hpp"
    c=root/"CoupledNetwork.cpp"
    header=h.read_text(encoding="utf-8")
    source=c.read_text(encoding="utf-8")
    if "forkInteriorElasticState" in header or "forkInteriorElasticState" in source:
        raise ValueError("research overlay already present")
    if "void CoupledNetwork::restoreCommitted(" not in source or "cloneCommitted() const" not in header:
        raise ValueError("reviewed checkpoint overlay required first")
    header=replace_once(header,"    void restoreCommitted(const std::string& payload);\n",
                        "    void restoreCommitted(const std::string& payload);\n"+DECL)
    source=replace_once(source,"void CoupledNetwork::rollback() noexcept {",IMPL+"void CoupledNetwork::rollback() noexcept {")
    h.write_text(header,encoding="utf-8")
    c.write_text(source,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream",type=Path)
    apply(p.parse_args().upstream)
