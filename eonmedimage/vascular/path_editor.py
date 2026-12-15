"""Session-local seed edits and a voxel-indexed union of shortest paths."""
from collections import defaultdict
from uuid import uuid4

import numpy as np

from ..core.image import ImageVolume
from ..label_editor import fingerprint
from ..segmentation import seed_index
from ..surface_preview import reconstruct
from .paths import image_paths


def _tree(mask, source, targets, paths):
    """Collapse only degree-two runs. Retain interior targets as explicit nodes."""
    parent = {source: None}
    children = defaultdict(list)
    endpoints = {v: k for k,v in targets.items()}
    rows = []
    if len(paths) != len(targets):
        raise ValueError("Missing target paths.")
    for (name,end), path in zip(targets.items(), paths):
        continuous = mask.spatial.index(path.points)
        ids = np.rint(continuous).astype(np.intp)
        if (not np.allclose(continuous,ids,rtol=0,atol=1e-6)
                or np.any(ids<0) or np.any(ids>=mask.shape)
                or not np.all(mask.data[tuple(ids.T)])
                or not np.all(np.abs(np.diff(ids,axis=0)).sum(axis=1)==1)
                or tuple(ids[0]) != source or tuple(ids[-1]) != end):
            raise ValueError("Path leaves the selected mask or violates six-connectivity.")
        chain = [tuple(map(int,v)) for v in ids]
        for a,b in zip(chain,chain[1:]):
            if b not in parent:
                parent[b] = a
                children[a].append(b)
            elif parent[b] != a:
                raise ValueError("Path has a cycle or conflicting predecessor.")
        rows.append(dict(name=name, points=path.points.tolist(), radii_mm=path.radii.tolist(),
                         length_mm=float(path.arc_length[-1])))
    indices = [p for p in parent if p==source or p in endpoints or len(children[p])!=1]
    node_id = {p:i for i,p in enumerate(indices)}
    nodes = [dict(id=node_id[p],index_xyz=list(p),point_lps_mm=mask.spatial.world(p).tolist(),
                  is_source=p==source, target=endpoints.get(p), child_count=len(children[p]))
             for p in indices]
    segments = []
    for p in indices:
        for q in children[p]:
            run = [p,q]
            while q not in node_id:
                q = children[q][0]
                run.append(q)
            xyz = mask.spatial.world(run)
            length = np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()
            segments.append(dict(start=node_id[p],end=node_id[q],length_mm=float(length),
                                 points=xyz.tolist()))
    return dict(paths=rows, nodes=nodes, segments=segments,
                unique_length_mm=sum(e["length_mm"] for e in segments))


class PathEditor:
    def __init__(self, volume, label):
        if (not isinstance(volume,ImageVolume) or volume.kind != "label"
                or volume.data.size > 8_000_000 or type(label) is not int
                or not 0 < label < 2**64):
            raise ValueError("Use a positive label and at most 8 million voxels.")
        self.mask = volume.with_data(volume.data == label,"mask")
        if not self.mask.data.any():
            raise ValueError("Selected label is absent.")
        self.label = label
        self.source_hash = fingerprint(volume)
        self.source = None
        self.targets = {}
        self.history = []
        self.report = None
        self.revision = uuid4().hex
        self._mesh = None
        self.proposal = None

    def mesh(self):
        if self._mesh is None:
            self._mesh = reconstruct(self.mask,[1])[1][0]
        return self._mesh

    def _index(self, point):
        idx = tuple(map(int,seed_index(self.mask,point)))
        if not self.mask.data[idx]:
            raise ValueError("Seed must lie in the selected label.")
        return idx

    def _commit(self, source, targets):
        seeds = list(targets.values()) + ([] if source is None else [source])
        if len(seeds)!=len(set(seeds)):
            raise ValueError("Each seed must occupy a different voxel.")
        if len(targets)>32:
            raise ValueError("At most 32 targets are supported.")
        if (source,targets) == (self.source,self.targets):
            raise ValueError("No seed change.")
        self.history = self.history[-63:] + [(self.source,self.targets)]
        self.source, self.targets = source, targets
        self.report = None
        self.revision = uuid4().hex

    def propose_seeds(self, minimum_mm=0.):
        from .skeleton import propose
        self.proposal = None
        self.proposal = propose(self.mask,minimum_mm)
        return self.proposal

    def apply_seeds(self, root):
        if self.proposal is None or type(root) is not int:
            raise ValueError("Review the endpoint proposal first.")
        points = [self._index(row["point_lps_mm"]) for row in self.proposal["endpoints"]]
        if not 0<=root<len(points):
            raise ValueError("Select a proposed endpoint as source.")
        self._commit(points[root],{f"Terminal {i+1}":p for i,p in enumerate(points) if i!=root})

    def set_source(self, point):
        self._commit(self._index(point),self.targets.copy())

    def set_target(self, name, point, *, replace=False):
        if not isinstance(name,str) or not name.isprintable() or not 1 <= len(name.strip()) <= 64:
            raise ValueError("Enter a branch name of 1–64 printable characters.")
        name = name.strip()
        if (name in self.targets) != replace:
            raise ValueError("Use a new name to add a target or select an existing target to move.")
        self._commit(self.source,{**self.targets,name:self._index(point)})

    def remove(self, name):
        if name not in self.targets:
            raise ValueError("Select an existing target.")
        self._commit(self.source,{k:v for k,v in self.targets.items() if k!=name})

    def undo(self):
        if not self.history:
            raise ValueError("No seed edit to undo.")
        self.source,self.targets = self.history.pop()
        self.report = None
        self.revision = uuid4().hex

    def extract(self):
        self.report = None
        if self.source is None or not self.targets:
            raise ValueError("Select a source and at least one target.")
        world = self.mask.spatial.world
        paths = image_paths(self.mask,world(self.source),[world(p) for p in self.targets.values()])
        if sum(len(path.points) for path in paths)>100_000:
            raise ValueError("Too many path vertices. Use fewer targets or crop the mask.")
        tree = _tree(self.mask,self.source,self.targets,paths)
        self.report = dict(schema="eonmedimage.centerline-proposal.v1", coordinate_system="LPS",
                           units="mm", label=str(self.label), source_sha256=self.source_hash,
                           status="unreviewed", clinical_validation=False,
                           method="six_neighbor_inverse_squared_clearance", **tree)
        return self.report
