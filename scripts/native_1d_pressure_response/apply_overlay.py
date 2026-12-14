"""Trace actual native adaptive FV pressure-window substeps, without changing updates."""
import argparse
from pathlib import Path
import subprocess

PIN = "7b446c23290821bd0c92e03e1230971c8901f780"

STRUCT = """struct ResearchPressurePort {
    std::size_t node;
    double interiorArea, interiorAxialFlow, starArea, starAxialFlow;
    double faceA0, beta, rho, externalPressure, diastolicPressure;
    double nativeOutflow, nativePressure;
};
struct ResearchPressureSubstep {
    double start, end, h, nextLimit;
    std::vector<ResearchPressurePort> ports;
    Vector endArea;
};
"""

TRACE_START = """            ResearchPressureSubstep trace{};
            trace.start=next.tstart;trace.end=end;trace.h=h;
"""

TRACE_PORT = """                    const bool traceInlet=port.end==End::inlet;
                    const int traceFace=traceInlet?0:v.M, traceCell=traceInlet?0:v.M-1;
                    trace.ports.push_back({port.node,
                        traceInlet?v.cellAl_hat[traceCell]:v.cellAr_hat[traceCell],
                        traceInlet?v.cellQl_hat[traceCell]:v.cellQr_hat[traceCell],
                        traceInlet?v.A0Star:v.AMStar,
                        traceInlet?v.Q0Star:v.QMStar,
                        v.A0Interface[traceFace],v.betaInterface[traceFace],v.rho,
                        v.Pext[traceCell],v.Pdiastole,sample.outflow,sample.pressure});
"""

TRACE_END = """            trace.nextLimit=limit;
            const auto& traceV=*i.plan->view()[0];
            trace.endArea.assign(traceV.Aold.begin(),traceV.Aold.end());
            result.researchTrace.push_back(std::move(trace));
"""


def replace_once(text, marker, replacement):
    if text.count(marker) != 1:
        raise ValueError("pinned 1D trace anchor missing or duplicated")
    return text.replace(marker,replacement,1)


def apply(root):
    root=Path(root).resolve()
    if subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()!=PIN:
        raise ValueError("wrong pinned Cardio1D revision")
    h=root/"include/eoncardio1d/CoupledNetwork.hpp"
    c=root/"CoupledNetwork.cpp"
    header,source=(p.read_text(encoding="utf-8") for p in (h,c))
    if "cloneCommitted() const" not in header or "void CoupledNetwork::restoreCommitted(" not in source:
        raise ValueError("reviewed checkpoint overlay required first")
    header=replace_once(header,"struct StepResult {",STRUCT+"\nstruct StepResult {")
    header=replace_once(header,"    std::size_t substeps=0;",
                        "    std::size_t substeps=0;\n    std::vector<ResearchPressureSubstep> researchTrace;")
    marker="    Impl::Trial saved;\n"
    guard="""    // Restrict this research build to the exact single elastic vessel.
    if(i.plan->view().size()!=1 || i.ports.size()!=2 || waveform || !subcycle)
        throw std::invalid_argument("reviewed two-port held-pressure trace required");
    const auto& traceV=*i.plan->view()[0];
    if(traceV.isVein() || traceV.visco || traceV.pressurization || traceV.trackC0D ||
       traceV.tree || traceV.M<4 || i.parallel ||
       i.ports[0].node!=1 || i.ports[1].node!=2 ||
       i.ports[0].end!=End::inlet || i.ports[1].end!=End::outlet ||
       ordered[0]->control!=Control::pressure || ordered[1]->control!=Control::pressure)
        throw std::invalid_argument("unsupported native trace configuration");
"""
    source=replace_once(source,marker,guard+marker)
    marker="            next.dt=h; next.tstart=end; ++next.step;\n"
    source=replace_once(source,marker,TRACE_START+marker)
    marker="                    auto& r=result.ports[k]; r.node=port.node; r.fluxState=sample;\n"
    source=replace_once(source,marker,TRACE_PORT+marker)
    marker="            limit=i.limit(); ++result.substeps;\n"
    source=replace_once(source,marker,marker+TRACE_END)
    h.write_text(header,encoding="utf-8")
    c.write_text(source,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream",type=Path)
    apply(p.parse_args().upstream)
