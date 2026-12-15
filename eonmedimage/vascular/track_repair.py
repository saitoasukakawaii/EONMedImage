"""Reversible edits screened against the other applied lumen."""
from copy import copy
import numpy as np
from ..backend import native

from .contours import signed_area
from .track_quality import audit


def _commit(track, trial):
    track.history = (track.history + [track.anchors])[-16:]
    track.anchors, track.rings, track.mesh = trial.anchors, trial.rings, trial.mesh


def smooth_station(track, opposite, index, strength):
    """One circular Laplacian step, preserving area and adjacent station geometry."""
    if (type(index) is not int or not track.first <= index <= track.last
            or type(strength) not in (float,int) or not 0 < strength <= 1):
        raise ValueError("Invalid station or smoothing strength.")
    j = index-track.first
    ring = track.rings[j]
    center = ring.mean(axis=0)
    if native is not None:
        proposal = native.laplacian(ring,strength)
    else:
        average = (np.roll(ring,1,axis=0)+np.roll(ring,-1,axis=0))/2
        proposal = ring + strength*(average-ring)
    area = signed_area(proposal)
    if area <= 0:
        raise ValueError("Smoothing would invert the ring.")
    proposal = center+(proposal-center)*np.sqrt(signed_area(ring)/area)
    anchors = track.anchors.copy()
    for k in (j-1,j+1):
        if 0 <= k < len(track.rings):
            anchors[k] = track.rings[k]-track.base[k]
    anchors[j] = proposal-track.base[j]
    trial = copy(track)
    trial._build(anchors)
    if not audit(trial,opposite)["passed"]:
        raise ValueError("Smoothed pair failed contact checks.")
    _commit(track,trial)


def repair_track(track, opposite):
    """Try successively smaller fractions of the active track's applied corrections."""
    if audit(track,opposite)["passed"]:
        raise ValueError("No contact to repair.")
    if not track.anchors:
        raise ValueError("No active corrections. Select the edited lumen or review the masks.")
    trial = copy(track)
    for fraction in (.75,.5,.25,0.):
        try:
            trial._build({j:fraction*d for j,d in track.anchors.items()} if fraction else {})
        except ValueError:
            continue
        if audit(trial,opposite)["passed"]:
            _commit(track,trial)
            return fraction
    raise ValueError("No passing correction found. Review the other lumen and original masks.")
