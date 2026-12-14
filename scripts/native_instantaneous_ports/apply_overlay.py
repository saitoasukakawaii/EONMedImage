"""Add a read-only research observer to the exact reviewed native 1D source.

Apply after the existing Coupling checkpoint patch. No time advancement,
history reconstruction, or changes to the user's installed library.
"""
import argparse
from pathlib import Path
import subprocess

PIN = "7b446c23290821bd0c92e03e1230971c8901f780"

STRUCT = """struct InstantaneousPortObservation {
    std::size_t node;
    End end;
    bool pressureBalanced;
    double interiorArea, interiorAxialFlow;
    double faceA0, faceBeta, density, externalPressure, diastolicPressure, c0;
    double cellA0, cellBeta, neighbourA0, neighbourBeta;
    PortSample sample;
};
"""
DECL = """    // Research only: fresh spatial reconstruction at dt=0 on a private clone.
    std::vector<InstantaneousPortObservation> observeElasticPorts(
        std::span<const PortCommand> commands) const;
"""
PLAN = """    // Research observer: no Euler update, no clock advance.
    void reconstructInstantaneousFacesForResearch() {
        for (int g=0; g<groups; ++g) reconstruct(g,0.);
    }

"""
IMPL = """std::vector<InstantaneousPortObservation> CoupledNetwork::observeElasticPorts(
        std::span<const PortCommand> commands) const {
    if (hasTrial()) throw std::logic_error("observation requires committed state");
    const auto& original=*impl;
    if (original.clock.step==0 || original.plan->view().size()!=1 ||
        original.ports.size()!=2 || commands.size()!=2)
        throw std::invalid_argument("reviewed committed single-vessel ring required");
    const auto& old=*original.plan->view()[0];
    if (old.isVein() || old.visco || old.pressurization || old.trackC0D ||
        old.tree || old.M<4)
        throw std::invalid_argument("unsupported instantaneous elastic observer");
    for (std::size_t k=0;k<2;++k) {
        if (commands[k].node!=original.ports[k].node ||
            commands[k].control!=Control::pressure ||
            !std::isfinite(commands[k].value))
            throw std::invalid_argument("ordered finite pressure commands required");
    }
    auto scratch=cloneCommitted();
    auto& i=*scratch->impl;
    auto& v=*i.plan->view()[0];
    i.plan->reconstructInstantaneousFacesForResearch();
    for (int j=0;j<v.M;++j) {
        if (!std::isfinite(v.cellAl_hat[j]) || v.cellAl_hat[j]<=0 ||
            !std::isfinite(v.cellAr_hat[j]) || v.cellAr_hat[j]<=0 ||
            !std::isfinite(v.cellQl_hat[j]) || !std::isfinite(v.cellQr_hat[j]))
            throw std::runtime_error("invalid instantaneous spatial reconstruction");
    }
    std::vector<InstantaneousPortObservation> out;
    for (std::size_t k=0;k<2;++k) {
        const auto& port=i.ports[k];
        const bool inlet=port.end==End::inlet;
        const int face=inlet?0:v.M, cell=inlet?0:v.M-1;
        const int neighbour=inlet?1:v.M-2;
        const double radiusRatio=1.+(commands[k].value-v.Pext[cell]-v.Pdiastole)/v.betaInterface[face];
        if (!std::isfinite(radiusRatio) || radiusRatio<=0.)
            throw std::invalid_argument("pressure outside positive arterial wall branch");
        const double a=inlet?v.cellAl_hat[cell]:v.cellAr_hat[cell];
        const double q=inlet?v.cellQl_hat[cell]:v.cellQr_hat[cell];
        const auto sample=resolve(v,port.end,commands[k]);
        out.push_back({port.node,port.end,v.wellBalancedArtery,a,q,
                       v.A0Interface[face],v.betaInterface[face],v.rho,
                       v.Pext[cell],v.Pdiastole,v.c0Interface[face],
                       v.A0[cell],v.beta[cell],v.A0[neighbour],v.beta[neighbour],
                       sample});
    }
    return out;
}

"""


def replace_once(text, marker, replacement):
    if text.count(marker) != 1:
        raise ValueError("pinned observer anchor missing or duplicated")
    return text.replace(marker,replacement,1)


def apply(root):
    root=Path(root).resolve()
    head=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if head!=PIN:
        raise ValueError("wrong pinned Cardio1D revision")
    h=root/"include/eoncardio1d/CoupledNetwork.hpp"
    c=root/"CoupledNetwork.cpp"
    p=root/"include/VesselPlan.h"
    header,source,plan=(f.read_text(encoding="utf-8") for f in (h,c,p))
    if ("observeElasticPorts" in header or "observeElasticPorts" in source
            or "reconstructInstantaneousFacesForResearch" in plan):
        raise ValueError("research observer overlay already present")
    if "void CoupledNetwork::restoreCommitted(" not in source or "cloneCommitted() const" not in header:
        raise ValueError("reviewed checkpoint overlay required first")
    header=replace_once(header,"struct VesselSnapshot {",STRUCT+"\nstruct VesselSnapshot {")
    header=replace_once(header,"    void restoreCommitted(const std::string& payload);\n",
                        "    void restoreCommitted(const std::string& payload);\n"+DECL)
    source=replace_once(source,"void CoupledNetwork::rollback() noexcept {",
                        IMPL+"void CoupledNetwork::rollback() noexcept {")
    marker="    // Throw only after leaving the team, including on the very last step.\n"
    plan=replace_once(plan,marker,PLAN+marker)
    for f,value in ((h,header),(c,source),(p,plan)):
        f.write_text(value,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream",type=Path)
    apply(p.parse_args().upstream)
