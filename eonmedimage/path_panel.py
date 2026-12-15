"""Local centerline proposal workflow for one explicit label."""
import json
from zipfile import BadZipFile
import numpy as np

from .io.volume import read_volume
from .picker_panel import pick_point
from .vascular.path_editor import PathEditor


def scene(editor,mesh):
    import plotly.graph_objects as go
    fig = go.Figure()
    if mesh is not None:
        p, f = mesh.points, mesh.faces
        fig.add_mesh3d(x=p[:,0],y=p[:,1],z=p[:,2],i=f[:,0],j=f[:,1],k=f[:,2],
                       color="#3eb4ae",opacity=.22,hoverinfo="skip",name="Mask")
    if editor.report:
        for i,edge in enumerate(editor.report["segments"]):
            x,y,z = np.asarray(edge["points"]).T
            fig.add_scatter3d(x=x,y=y,z=z,mode="lines",line=dict(width=7),
                              name=f"Segment {i+1} · {edge['length_mm']:.2f} mm")
    seeds = list(editor.targets.items())
    if editor.source is not None:
        seeds.insert(0,("Source",editor.source))
    if seeds:
        x,y,z = editor.mask.spatial.world([p for _,p in seeds]).T
        fig.add_scatter3d(x=x,y=y,z=z,mode="markers+text",text=[k for k,_ in seeds],
                          marker=dict(size=5,color=["#f18c3c" if p==editor.source else "#5b83df"
                                                    for _,p in seeds]),name="Seeds")
    fig.update_layout(scene=dict(aspectmode="data",xaxis_title="L (mm)",yaxis_title="P (mm)",
                                 zaxis_title="S (mm)"),height=475,margin=dict(l=0,r=0,t=5,b=0),
                      legend=dict(orientation="h"),uirevision=editor.source_hash)
    return fig


def automatic_seeds(st,editor):
    with st.expander("Suggest terminal seeds from the mask"):
        st.caption("Thin one connected label. Exclude short terminal runs in one pass. "
                   "Short real branches may also be excluded. Review all endpoints.")
        threshold = st.number_input("Minimum terminal length (mm)",min_value=0.,value=0.,step=.5,
                                    key="branch_minimum")
        if st.button("Find skeleton endpoints",key="branch_propose"):
            try:
                editor.propose_seeds(threshold)
            except ValueError as exc:
                st.warning(str(exc))
        report = editor.proposal
        if not report or threshold!=report["minimum_length_mm"]:
            return
        ends = report["endpoints"]
        st.write(f'{len(ends)} proposed terminals · {len(report["excluded"])} excluded · '
                 f'{report["junction_voxels"]} junction voxels')
        st.dataframe([{"Terminal":str(i+1) if i<len(ends) else "Excluded",
                       "LPS mm":str(np.round(r["point_lps_mm"],3).tolist()),
                       "Length mm":r["terminal_length_mm"]}
                      for i,r in enumerate(ends+report["excluded"])],hide_index=True)
        root = st.selectbox("Source terminal",list(range(1,len(ends)+1)),index=None,
                            key=f"root_{editor.source_hash}_{editor.label}_{threshold}")
        if st.button("Replace seeds with reviewed endpoints",key="branch_accept",disabled=root is None):
            try:
                editor.apply_seeds(root-1)
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))


def render(st):
    st.subheader("Centerline branch editor")
    st.caption("Choose one foreground label. Set a source and named targets on the same connected region. "
               "Selections and extracted paths stay local to this session.")
    source = st.text_input("Local integer label volume",key="branch_path")
    label = st.text_input("Foreground label ID",value="1",key="branch_id")
    key = "branch_session"
    if not st.checkbox("I reviewed the label and local file permissions.",key="branch_review"):
        st.session_state.pop(key,None)
        return
    identity = (source,label)
    if st.button("Load vessel label",key="branch_load"):
        st.session_state.pop(key,None)
        try:
            editor = PathEditor(read_volume(source,"label"),int(label))
        except (ValueError,KeyError,OSError,RuntimeError,TypeError,OverflowError,BadZipFile) as exc:
            st.error(f"Cannot load the selected label ({type(exc).__name__}). Check the ID, file and voxel limit.")
            return
        st.session_state[key] = (identity,editor)
        for widget in ("branch_xyz","branch_name","branch_selected"):
            st.session_state.pop(widget,None)
    session = st.session_state.get(key)
    if not session or identity != session[0]:
        return
    editor = session[1]
    try:
        mesh = editor.mesh()
    except (ValueError,RuntimeError) as exc:
        st.warning(f"Surface unavailable. Use LPS seeds. {exc}")
        mesh = None
    automatic_seeds(st,editor)
    manual = mesh is None or st.checkbox("Enter seeds in LPS millimetres",key="branch_manual")
    if manual:
        raw = st.text_input("Seed LPS x y z (mm)",key="branch_xyz")
        point = None
        if raw.strip():
            try:
                idx = editor._index([float(v) for v in raw.split()])
                point = editor.mask.spatial.world(idx).tolist()
                st.caption(f"Snapped voxel {idx} · LPS {point} mm")
            except (ValueError,OverflowError) as exc:
                st.warning(str(exc))
    else:
        selected = pick_point(st,editor.mask,mesh,1,editor.revision,key="branch_canvas",purpose="seed")
        point = selected["center_lps_mm"] if selected else None
    name = st.text_input("New target name",key="branch_name")
    a,b = st.columns(2)
    try:
        if a.button("Set source",key="branch_set",disabled=point is None):
            editor.set_source(point)
            st.rerun()
        if b.button("Add target",key="branch_add",disabled=point is None or not name.strip()):
            editor.set_target(name,point)
            st.rerun()
        if editor.targets:
            target = st.selectbox("Existing target",list(editor.targets),key="branch_selected")
            a,b = st.columns(2)
            if a.button("Move target to seed",key="branch_move",disabled=point is None):
                editor.set_target(target,point,replace=True)
                st.rerun()
            if b.button("Remove target",key="branch_remove"):
                editor.remove(target)
                st.rerun()
        if st.button("Undo seed edit",key="branch_undo",disabled=not editor.history):
            editor.undo()
            st.rerun()
        if st.button("Extract centerlines",key="branch_extract",type="primary",
                     disabled=editor.source is None or not editor.targets):
            with st.spinner("Tracing paths inside the selected label"):
                editor.extract()
    except (ValueError,RuntimeError,OverflowError) as exc:
        st.error(str(exc))
    if editor.source is None and not editor.targets:
        return
    try:
        st.plotly_chart(scene(editor,mesh),key="branch_scene")
    except ImportError:
        st.warning("Install eonmedimage[gui] for the 3D path preview.")
    if not editor.report:
        st.caption("Extract again after any seed change. Previous results have been cleared.")
        return
    report = editor.report
    a,b,c = st.columns(3)
    a.metric("Targets",len(report["paths"]))
    b.metric("Junctions",sum(n["child_count"]>1 for n in report["nodes"]))
    c.metric("Unique grid length",f'{report["unique_length_mm"]:.2f} mm')
    st.dataframe([{"Target":p["name"],"Samples":len(p["points"]),
                   "Grid length (mm)":p["length_mm"],"Min clearance (mm)":min(p["radii_mm"])}
                  for p in report["paths"]],hide_index=True)
    if any(n["target"] and n["child_count"] for n in report["nodes"]):
        st.warning("An assigned target lies on another route. It is an interior node.")
    st.caption("Each route includes its shared trunk. Unique length counts each grid edge once. "
               "Six-neighbor grid paths may overestimate oblique lengths. Clearance is a voxel "
               "distance transform, not a measured lumen radius. Review before reuse.")
    st.download_button("Download centerline proposal",json.dumps(report,allow_nan=False),
                       "centerlines.json","application/json",key="branch_download")
    if st.checkbox("Reconstruct branch ports",key="branch_enable_ports"):
        from .branch_panel import render as render_ports
        render_ports(st,editor)
