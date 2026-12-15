"""Bounded, non-destructive label editing with replayable undo/redo."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from .backend import native

from .core.image import ImageVolume
from .io.volume import read_volume

MAX_VOXELS = 8_000_000
MAX_EVENTS = 256
MAX_EDITS = 1_000_000
SCHEMA = "eonmedimage.label-edit-session.v1"


def fingerprint(volume):
    """Stable identity of native dtype, xyz voxel bytes and physical geometry."""
    a = np.ascontiguousarray(volume.data)
    meta = {"shape":list(a.shape),"dtype":a.dtype.str,"kind":volume.kind,
            "spatial":volume.spatial.to_dict()}
    h = hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(",",":"),
                                   allow_nan=False).encode("utf-8"))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _point(v):
    if (not isinstance(v,(tuple,list)) or len(v)!=3
            or any(type(x) not in (int,float) or not math.isfinite(x) for x in v)):
        raise ValueError("finite LPS center required")
    return np.asarray(v,dtype=float)


class LabelSession:
    """Sparse exact edits on one immutable native grid.

    Events describe attempted successful state changes only. Undo and redo
    preserve an auditable history even after a new stroke discards redo.
    The total edited-voxel budget counts every accepted brush, including
    subsequently undone brushes. Failed operations are atomic.
    """
    def __init__(self, labels, allowed, *, max_edits=100_000):
        if (not isinstance(labels,ImageVolume) or labels.kind!="label"
                or labels.data.size>MAX_VOXELS):
            raise ValueError("bounded integer label volume required")
        if type(max_edits) is not int or not 1<=max_edits<=MAX_EDITS:
            raise ValueError("explicit bounded edit budget required")
        limit = 1 if labels.data.dtype.kind=="b" else int(np.iinfo(labels.data.dtype).max)
        if (not isinstance(allowed,(list,tuple,set)) or not 1<=len(allowed)<=256
                or any(type(x) is not int or not 0<=x<=limit for x in allowed)
                or len(set(allowed))!=len(allowed)):
            raise ValueError("explicit representable unique integer label IDs required")
        if any(int(x) not in allowed for x in np.unique(labels.data)):
            raise ValueError("source contains labels outside allowed IDs")
        self._source = labels
        self._original_hash = fingerprint(labels)
        self._allowed = tuple(sorted(allowed))
        self._max_edits = max_edits
        self._data = np.array(labels.data,copy=True,order="C")
        self._undo = []
        self._redo = []
        self._events = []
        self._edited = 0

    @property
    def can_undo(self):
        return bool(self._undo)

    @property
    def can_redo(self):
        return bool(self._redo)

    def volume(self):
        return self._source.with_data(self._data,"label")

    def _room(self):
        if len(self._events)>=MAX_EVENTS:
            raise ValueError("session event budget exceeded")

    def brush(self, center_lps_mm, radius_mm, old, new):
        """Change only matching old labels at voxel centers inside an LPS sphere."""
        self._room()
        center = _point(center_lps_mm)
        if (type(radius_mm) not in (int,float) or not math.isfinite(radius_mm)
                or not 0<radius_mm<=1000 or type(old) is not int or type(new) is not int
                or old not in self._allowed or new not in self._allowed or old==new):
            raise ValueError("explicit guarded physical brush required")
        sp = self._source.spatial
        c = sp.index(center)
        bound = np.asarray(self._data.shape)-1
        tol = 64*np.finfo(float).eps*max(1.,float(bound.max()))
        if not np.isfinite(c).all() or np.any(c < -tol) or np.any(c > bound+tol):
            raise ValueError("brush center outside voxel-center support")
        # A conservative axis-aligned bounding box in index space, then
        # exact physical Euclidean distance using the full affine.
        extent = radius_mm*np.linalg.norm(np.linalg.inv(sp.matrix),axis=1)
        if not np.isfinite(extent).all():
            raise ValueError("nonfinite brush extent")
        lo = np.floor(np.maximum(c-extent,0)).astype(np.intp)
        hi = np.ceil(np.minimum(c+extent,bound)).astype(np.intp)+1
        sl = tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))
        with np.errstate(over="ignore",invalid="ignore"):
            scaled = sp.matrix/radius_mm
            if not np.isfinite(scaled).all():
                raise ValueError("brush numeric range exceeded")
            if native is not None:
                within = native.stroke(tuple(hi-lo), c-lo, scaled, (0.,0.,0.), 1.)
            else:
                d = [a-x for a,x in zip(np.ogrid[sl],c)]
                distance = sum((sum(scaled[i,j]*d[j] for j in range(3)))**2
                               for i in range(3))
                within = distance<=1.+32*np.finfo(float).eps
        old_value = np.asarray(old,dtype=self._data.dtype)
        match = within & (self._data[sl]==old_value)
        count = int(match.sum())
        if count==0:
            raise ValueError("brush changes no matching voxels")
        if self._edited+count>self._max_edits:
            raise ValueError("cumulative edit budget exceeded")
        xyz = tuple(a+b for a,b in zip(np.nonzero(match),lo))
        flat = np.ravel_multi_index(xyz,self._data.shape)
        event = {"action":"brush","center_lps_mm":center.tolist(),"radius_mm":float(radius_mm),
                 "from":str(old),"to":str(new),"changed_voxels":count,
                 "clipped_at_voxel_centers":bool(np.any(c-extent < -tol) or np.any(c+extent > bound+tol))}
        return self._commit(flat,old,new,event)

    def _commit(self,flat,old,new,event):
        self._data.ravel()[flat] = new
        self._undo.append((flat,old,new,len(self._events)))
        self._redo.clear()
        self._edited+=len(flat)
        self._events.append(event)
        return json.loads(json.dumps(event,allow_nan=False))

    def stroke(self, indices_xyz, radius_mm, old, new, *, preview=False):
        """Sweep a physical sphere along adjacent native voxel centers, once per voxel."""
        self._room()
        if (not isinstance(indices_xyz,list) or not 1 <= len(indices_xyz) <= 256
                or any(not isinstance(p,list) or len(p)!=3 or any(
                    type(x) is not int or not 0<=x<n for x,n in zip(p,self._data.shape))
                       for p in indices_xyz)):
            raise ValueError("Expected 1–256 in-volume voxel centers.")
        if (type(radius_mm) not in (float,int) or not 0 < radius_mm <= 1000
                or type(old) is not int or type(new) is not int or old == new
                or old not in self._allowed or new not in self._allowed or old == 0):
            raise ValueError("Choose distinct permitted labels and a positive radius.")
        # Bound the serialized Unicode receipt as well as the per-operation work.
        if sum(len(e.get("indices_xyz",[])) for e in self._events)+len(indices_xyz)>4096:
            raise ValueError("Session stroke sample limit exceeded.")
        points = np.asarray(indices_xyz,dtype=np.intp)
        if np.any(np.abs(np.diff(points,axis=0))>1):
            raise ValueError("Surface jump detected. Use a shorter stroke or rotate the view.")
        if not np.all(self._data[tuple(points.T)] == np.asarray(old,dtype=self._data.dtype)):
            raise ValueError("Every center must match the selected source label.")
        grid = self._source.spatial
        bound = np.asarray(self._data.shape)-1
        extent = radius_mm*np.linalg.norm(np.linalg.inv(grid.matrix),axis=1)
        if not np.isfinite(extent).all() or not np.isfinite(grid.matrix/radius_mm).all():
            raise ValueError("Invalid stroke scale.")
        clipped = bool(np.any(points.min(axis=0)-extent < 0) or np.any(points.max(axis=0)+extent > bound))
        selected = np.zeros(self._data.shape,bool)
        work = 0
        # Distance to the closest point of each closed segment, in LPS mm.
        for a,b in zip(points, points[1:] if len(points)>1 else points):
            lo = np.floor(np.maximum(np.minimum(a,b)-extent,0)).astype(np.intp)
            hi = np.ceil(np.minimum(np.maximum(a,b)+extent,bound)).astype(np.intp)+1
            work += int(np.prod(hi-lo))
            if work > 16_000_000 or np.prod(hi-lo)>1_000_000:
                raise ValueError("Stroke work limit exceeded. Reduce radius or stroke length.")
            sl = tuple(slice(i,j) for i,j in zip(lo,hi))
            vector = grid.matrix @ (b-a)
            if native is not None:
                selected[sl] |= native.stroke(tuple(hi-lo),a-lo,grid.matrix,vector,radius_mm)
                continue
            offsets = np.ogrid[sl]
            delta = [g-x for g,x in zip(offsets,a)]
            local = [sum(grid.matrix[i,j]*delta[j] for j in range(3)) for i in range(3)]
            length2 = vector @ vector
            t = np.clip(sum(x*y for x,y in zip(local,vector))/length2,0,1) if length2 else 0.
            distance = sum(((x-t*y)/radius_mm)**2 for x,y in zip(local,vector))
            selected[sl] |= distance <= 1.+32*np.finfo(float).eps
        selected &= self._data == np.asarray(old,dtype=self._data.dtype)
        count = int(selected.sum())
        if not count or self._edited+count > self._max_edits:
            raise ValueError("Stroke exceeds cumulative voxel edit budget.")
        event = dict(action="stroke",indices_xyz=points.tolist(),radius_mm=float(radius_mm),
                     changed_voxels=count,clipped_at_voxel_centers=clipped,
                     **{"from":str(old),"to":str(new)})
        if preview:
            return event
        return self._commit(np.flatnonzero(selected),old,new,event)

    def undo(self):
        self._room()
        if not self._undo:
            raise ValueError("no stroke to undo")
        flat,old,new,i = self._undo[-1]
        if not np.all(self._data.ravel()[flat]==np.asarray(new,dtype=self._data.dtype)):
            raise ValueError("undo state mismatch")
        self._data.ravel()[flat] = old
        self._redo.append(self._undo.pop())
        self._events.append({"action":"undo","brush_event_index":i})

    def redo(self):
        self._room()
        if not self._redo:
            raise ValueError("no stroke to redo")
        flat,old,new,i = self._redo[-1]
        if not np.all(self._data.ravel()[flat]==np.asarray(old,dtype=self._data.dtype)):
            raise ValueError("redo state mismatch")
        self._data.ravel()[flat] = new
        self._undo.append(self._redo.pop())
        self._events.append({"action":"redo","brush_event_index":i})

    def report(self):
        # JSON roundtrip detaches nested mutable event fields from the session.
        return {"schema":SCHEMA,"source_sha256":self._original_hash,
                "result_sha256":fingerprint(self.volume()),
                "allowed_labels":[str(k) for k in self._allowed],
                "max_edits":self._max_edits,"cumulative_brush_voxel_edits":self._edited,
                "net_changed_voxels":int(np.count_nonzero(self._data!=self._source.data)),
                "undo_depth":len(self._undo),"redo_depth":len(self._redo),
                "events":json.loads(json.dumps(self._events,allow_nan=False)),
                "coordinate_system":"LPS","units":"mm",
                "status":"UNREVIEWED_EDIT_PROPOSAL","clinical_validation":False}


def _label_id(s):
    if not isinstance(s,str) or not s.isascii() or not s.isdecimal() or len(s)>20:
        raise ValueError("canonical decimal label ID required")
    n = int(s)
    if str(n)!=s or n>=2**64:
        raise ValueError("canonical uint64 label ID required")
    return n


def replay(labels, report):
    """Reconstruct successful edits, compare every event and final identity."""
    if (not isinstance(report,dict) or report.get("schema")!=SCHEMA
            or report.get("source_sha256")!=fingerprint(labels)
            or not isinstance(report.get("events"),list) or len(report["events"])>MAX_EVENTS
            or not isinstance(report.get("allowed_labels"),list)):
        raise ValueError("source or edit receipt identity mismatch")
    session = LabelSession(labels,[_label_id(s) for s in report["allowed_labels"]],
                           max_edits=report["max_edits"])
    for event in report["events"]:
        if not isinstance(event,dict):
            raise ValueError("invalid edit event")
        if event.get("action")=="brush":
            session.brush(event["center_lps_mm"],event["radius_mm"],
                          _label_id(event["from"]),_label_id(event["to"]))
        elif event.get("action")=="stroke":
            session.stroke(event["indices_xyz"],event["radius_mm"],
                           _label_id(event["from"]),_label_id(event["to"]))
        elif event.get("action")=="undo":
            session.undo()
        elif event.get("action")=="redo":
            session.redo()
        else:
            raise ValueError("unknown edit event")
        if session._events[-1]!=event:
            raise ValueError("edit event differs on replay")
    if session.report()!=report:
        raise ValueError("replayed edit receipt differs")
    return session


def save_proposal(session, path):
    """One exclusive local NPZ contains edited label voxels and replay receipt."""
    report = session.report()
    if not report["net_changed_voxels"]:
        raise ValueError("no net label edits to save")
    out = Path(path)
    if out.suffix.lower()!=".npz" or out.exists() or out.is_symlink():
        raise ValueError("new NPZ proposal required")
    vol = session.volume()
    # A single file avoids split-output identity problems. No source overwrite.
    # Exclusive creation prevents overwriting; remove only our incomplete file
    # if compression or the local write fails.
    created=False
    try:
        with out.open("xb") as f:
            created=True
            np.savez_compressed(f,data=vol.data,spatial=json.dumps(vol.spatial.to_dict()),
                                receipt=json.dumps(report,sort_keys=True,allow_nan=False))
    except (OSError,ValueError,RuntimeError):
        if created:
            out.unlink(missing_ok=True)
        raise
    return report


def verify_proposal(labels, path):
    """Replay and compare exact data and geometry; receipt is not approval."""
    from zipfile import ZipFile
    from .core.image import Spatial
    p=Path(path)
    if not p.is_file() or p.is_symlink() or p.suffix.lower()!=".npz":
        raise ValueError("local proposal NPZ required")
    with ZipFile(p) as z:
        items=z.infolist()
        if (len(items)!=3 or {x.filename for x in items}!={"data.npy","spatial.npy","receipt.npy"}
                or sum(x.file_size for x in items)>MAX_VOXELS*8+2_000_000):
            raise ValueError("unexpected or oversized proposal archive")
    with np.load(p,allow_pickle=False) as z:
        raw=z["receipt"]
        spatial=z["spatial"]
        data=z["data"]
        if (raw.shape!=() or raw.dtype.kind!="U" or raw.nbytes>1_000_000
                or spatial.shape!=() or spatial.dtype.kind!="U"
                or data.shape!=labels.shape or data.dtype!=labels.data.dtype):
            raise ValueError("invalid proposal payload")
        def unique(items):
            out=dict(items)
            if len(out)!=len(items):
                raise ValueError("duplicate proposal receipt key")
            return out
        report=json.loads(raw.item(),object_pairs_hook=unique)
        result=ImageVolume(data,Spatial.from_dict(json.loads(spatial.item())),"label")
    session=replay(labels,report)
    if fingerprint(result)!=report["result_sha256"] or not report["net_changed_voxels"]:
        raise ValueError("proposal data differs from replay")
    return session


def verify_files(source,proposal):
    labels=read_volume(source,"label")
    return verify_proposal(labels,proposal).report()
