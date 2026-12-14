"""Research-only, revision-gated 0D storage fork; no installed library edits."""
import argparse
from pathlib import Path
import subprocess

ZERO_PIN = "01d285332ca03dda19558f3aeb7b230e3ce13f57"
COUPLING_PIN = "fb4419b0b3e56a053c5d061953e454108e3a92c3"

NETWORK_DECL = """    // Research: same-time algebraic recovery for a passive/cosine BE storage network.
    State recoverElasticStorage(double time, const State& previous,
                                const std::vector<double>& volume_ml) const;
"""
NETWORK_IMPL = """State Network::recoverElasticStorage(double time, const State& previous,
                                     const std::vector<double>& volume_ml) const {
    require(finite(time) && time>0 && !cfg_.rk4 &&
            cfg_.hearts.empty() && cfg_.diaphragms.empty() && cfg_.coronary.empty() &&
            previous.motion.empty() && previous.ppc.empty() &&
            volume_ml.size()==cfg_.nodes.size() && previous.v.size()==volume_ml.size() &&
            previous.p.size()==volume_ml.size() && previous.q.size()==links_.size(),
            "Unsupported elastic storage fork");
    State next=previous;
    const auto E=elastance(time);
    for (std::size_t i=0;i<volume_ml.size();++i) {
        const auto& n=cfg_.nodes[i];
        require(finite(volume_ml[i]) && n.s==0 && n.slope==0 && n.beta==0 &&
                n.pactive==0 && n.qsource==0, "Unsupported storage law");
        if(n.activation==Activation::pressure) {
            require(volume_ml[i]==0 && previous.v[i]==0, "Pressure node cannot store volume");
            next.p[i]=n.pext;
        } else {
            require((n.activation==Activation::passive || n.activation==Activation::cosine) &&
                    E[i]>0 && finite(E[i]) && volume_ml[i]>0,
                    "Positive elastic storage required");
            next.p[i]=n.pext+E[i]*(volume_ml[i]-n.v0);
        }
        require(finite(next.p[i]), "Nonfinite recovered pressure");
        next.v[i]=volume_ml[i];
    }
    for(std::size_t j=0;j<links_.size();++j) {
        const auto& e=cfg_.branches[j];
        require(e.r>0 && finite(e.r) && e.l==0 && e.k==0 && e.cq==0 &&
                e.kp==0 && !e.dynamic_valve && !e.bed, "Unsupported branch state");
        const auto [a,b]=links_[j];
        next.q[j]=flow(e,next.p[a]-next.p[b],previous.q[j],0.,true).q;
    }
    // qforward/qmean describe the previous step, not the recovered instantaneous flux.
    return next;
}

"""
ADAPTER_DECL = """    // Detached, separate-volume-conserving same-time impulse; input SI m3.
    std::unique_ptr<Cardio0DAdapter> forkElasticStorage(const Vector& storage_m3) const;
"""
ADAPTER_IMPL = """std::unique_ptr<Cardio0DAdapter> Cardio0DAdapter::forkElasticStorage(const Vector& v) const {
    if(time_<=0 || external_!=0 || supplied_!=0 || !other_crossings_.empty() ||
       ports_!=std::vector<std::size_t>{0,1} || cfg_.nodes.size()!=5 ||
       cfg_.branches.size()!=4 || v.size()!=3)
        throw std::invalid_argument("Reviewed accepted 0D ring required");
    const std::vector<std::string> names{"upstream","downstream","ventricle","arterial","venous"};
    const std::vector<std::string> branches{"proximal","distal","mitral","aortic"};
    const std::vector<std::string> from{"arterial","downstream","venous","ventricle"};
    const std::vector<std::string> to{"upstream","venous","ventricle","arterial"};
    for(std::size_t i=0;i<names.size();++i)
        if(cfg_.nodes[i].name!=names[i])throw std::invalid_argument("Unexpected node topology");
    for(std::size_t j=0;j<branches.size();++j) {
        const auto& e=cfg_.branches[j];
        if(e.name!=branches[j] || e.from!=from[j] || e.to!=to[j] || e.valve!=(j>=2))
            throw std::invalid_argument("Unexpected branch topology");
    }
    auto volume=state_.v;
    for(std::size_t i=0;i<v.size();++i) {
        if(!std::isfinite(v[i]) || v[i]<=0)throw std::invalid_argument("Positive finite storage required");
        volume[i+2]=v[i]/m3_per_ml;
    }
    const double old_total=std::accumulate(state_.v.begin(),state_.v.end(),0.);
    const double new_total=std::accumulate(volume.begin(),volume.end(),0.);
    if(!std::isfinite(new_total) ||
       std::abs(new_total-old_total)>64*std::numeric_limits<double>::epsilon()*old_total)
        throw std::invalid_argument("Fork must preserve separate 0D inventory");
    auto out=std::make_unique<Cardio0DAdapter>(*this);
    const eon::cardio::Network net(cfg_);
    out->state_=net.recoverElasticStorage(time_,state_,volume);
    return out;
}

"""


def checked(root, pin):
    root = Path(root).resolve()
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True)
    if head != pin or dirty:
        raise ValueError("exact clean pinned source checkout required")
    return root


def replace_once(text, marker, insertion):
    if text.count(marker) != 1:
        raise ValueError("pinned source anchor missing or duplicated")
    return text.replace(marker, insertion+marker, 1)


def apply(zero, coupling):
    z, c = checked(zero, ZERO_PIN), checked(coupling, COUPLING_PIN)
    edits = [
        (z/"include/eoncardio0d/cardio.hpp", "private:\n    struct Link", NETWORK_DECL),
        (z/"src/network.cpp", "State Network::solve(double time,", NETWORK_IMPL),
        (c/"include/eoncardiocoupling/cardio0d_adapter.hpp", "    double storage_change_m3() const;", ADAPTER_DECL),
        (c/"src/cardio0d_adapter.cpp", "void Cardio0DAdapter::validate_checkpoint_time", ADAPTER_IMPL),
    ]
    replacements = [(p, replace_once(p.read_text(encoding="utf-8"), anchor, insert))
                    for p, anchor, insert in edits]
    for path, contents in replacements:
        path.write_text(contents, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cardio0d", type=Path)
    p.add_argument("coupling", type=Path)
    a = p.parse_args()
    apply(a.cardio0d, a.coupling)
