"""Interactive station correction in the existing section explorer."""
from base64 import b64encode
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from .vascular.contours import signed_area
from .vascular.section_track import SectionTrack


def preview(track, j, opposite=None):
    import plotly.graph_objects as go
    p, f = track.mesh.points, track.mesh.faces
    fig = go.Figure()
    fig.add_mesh3d(x=p[:,0],y=p[:,1],z=p[:,2],i=f[:,0],j=f[:,1],k=f[:,2],
                   color="#28b6b1",opacity=.55,hoverinfo="skip")
    if opposite is not None:
        p,f = opposite.mesh.points,opposite.mesh.faces
        fig.add_mesh3d(x=p[:,0],y=p[:,1],z=p[:,2],i=f[:,0],j=f[:,1],k=f[:,2],
                       color="#a78bfa",opacity=.42,hoverinfo="skip")
    for i in sorted(set(track.anchors) | {j}):
        ring = track.frames[i].world(track.rings[i])
        x,y,z = np.vstack([ring,ring[0]]).T
        fig.add_scatter3d(x=x,y=y,z=z,mode="lines",name=f"Station {i+track.first}",
                          line=dict(width=6,color="#ed4561" if i==j else "#ffc462"))
    fig.update_layout(scene=dict(aspectmode="data",xaxis_title="L (mm)",yaxis_title="P (mm)",
                                 zaxis_title="S (mm)"), height=460, margin=dict(l=0,r=0,t=0,b=0),
                      showlegend=False,uirevision="section-track")
    return fig


def render(st, view, key, image):
    from streamlit.components.v1 import declare_component
    if view.history:
        st.warning("Restore the reviewed path to start a new contour track.")
        return
    end = len(view.path.points)-1
    a,b = st.columns(2)
    name = a.selectbox("Lumen to trace", ["true_lumen","false_lumen"], key="track_name")
    first,last = b.slider("Inclusive station range",0,end,(0,min(10,end)),key="track_range")
    state = st.session_state.get(key)
    other = "false_lumen" if name=="true_lumen" else "true_lumen"
    st.caption("Switch lumina without retracing. Trace sections replaces both tracks and undo histories.")
    if st.button("Trace sections",key="track_create"):
        try:
            track = SectionTrack(view,name,first,last)
        except ValueError as exc:
            st.error(str(exc))
            return
        try:
            opposite = SectionTrack(view,other,first,last)
        except ValueError as exc:
            opposite = None
            st.warning(f"Only the active lumen can be traced. {exc}")
        state = dict(track=track,opposite=opposite,revision=uuid4().hex,station=None)
        st.session_state[key] = state
        st.session_state.pop("track_index",None)
    if not state:
        return
    track = state["track"]
    opposite = state["opposite"]
    if name!=track.name and opposite is not None:
        track,opposite = opposite,track
        state.update(track=track,opposite=opposite,revision=uuid4().hex)
        state.pop("screen",None)
    if (name,first,last)!=(track.name,track.first,track.last):
        st.info("Trace the selected range to replace the existing track.")
        return
    index = st.slider("Correction station",first,last,first,key="track_index")
    if index!=state["station"]:
        state.update(station=index,revision=uuid4().hex)
    rev = state["revision"]
    j = index-first
    st.caption("Apply handles before switching stations. Corrections blend by path distance between "
               "anchors and extend unchanged beyond them. Pin an unchanged station to limit propagation.")
    if opposite is None:
        st.warning("Single lumen only. Paired checks, smoothing, repair and mesh ZIP are unavailable.")
    else:
        from .vascular.track_quality import audit
        if "screen" not in state:
            try:
                state["screen"] = audit(track,opposite)
            except ValueError as exc:
                state["screen"] = str(exc)
        screen = state["screen"]
        if isinstance(screen,str):
            st.error(f"Screen incomplete. {screen}")
        elif screen["passed"]:
            st.caption("Applied pair · no contact detected. Violet shows the other lumen.")
        else:
            starts = sorted({first+face//screen["faces_per_interval"]
                             for check in screen["checks"].values()
                             for pair in check["first_face_pairs"] for face in pair})
            st.error(f'Applied pair has contact. Interval starts {starts}, '
                     f'overlapping stations {screen["overlap_stations"]}. Mesh ZIP blocked.')
    if "notice" in state:
        st.info(state.pop("notice"))
    left,right = st.columns(2)
    with left:
        rgb = image(view.planes[index])
        component = declare_component("eon_section_track",path=str(Path(__file__).with_name("track_static")))
        event = component(rgb=b64encode(rgb.tobytes()).decode(),side=len(rgb),span=len(rgb)*view.step,
                          revision=rev,ring=track.rings[j].tolist(),source=track.base[j].tolist(),
                          opposite=None if opposite is None else opposite.rings[j].tolist(),
                          key="track_canvas",default=None)
        uv = track.rings[j]
        if isinstance(event,dict) and event.get("revision")==rev:
            uv = event.get("points")
        a,b = st.columns(2)
        apply = a.button("Apply and propagate",key="track_apply_"+rev)
        undo = b.button("Undo propagation",disabled=not track.history,key="track_undo")
        pin = st.button("Pin original contour here",key="track_pin_"+rev)
        pending = isinstance(uv,list) and uv!=track.rings[j].tolist()
        smooth = repair = False
        if opposite is not None:
            strength = st.slider("Local smoothing strength",.1,1.,.4,.1,key="track_strength")
            smooth = st.button("Smooth this station",disabled=pending,key="smooth_"+rev)
            repair = st.button("Reduce all active edits to clear contacts",key="repair_"+rev,
                               disabled=pending or isinstance(screen,str) or screen["passed"])
        if apply or undo or pin or smooth or repair:
            try:
                from .vascular.track_repair import smooth_station, repair_track
                if smooth:
                    smooth_station(track,opposite,index,strength)
                elif repair:
                    kept = repair_track(track,opposite)
                    state["notice"] = f"Retained {kept:.0%} of active corrections. Undo to restore."
                elif apply or pin:
                    track.edit(index,track.base[j] if pin else uv)
                else:
                    track.undo()
            except (ValueError,TypeError) as exc:
                st.warning(f"Track unchanged. {exc}")
            else:
                state.pop("screen",None)
                state["revision"] = uuid4().hex
                st.rerun()
    with right:
        st.plotly_chart(preview(track,j,opposite),key="track_mesh")
    st.write(f"Applied area {signed_area(track.rings[j]):.2f} mm² · "
             f"source polygon {signed_area(track.base[j]):.2f} mm² · "
             f"anchors {sorted(i+first for i in track.anchors)}")
    st.caption("Preview and download use applied rings only. The original masks and profile below stay "
               "unchanged. Open ends. The inspection JSON is available independently of mesh checks.")
    if isinstance(event,dict) and event.get("revision")==rev and uv!=track.rings[j].tolist():
        st.info("Apply or revert the pending handles before download.")
        return
    if st.checkbox("I reviewed all applied rings and displayed surfaces.",key="track_review_"+rev):
        st.download_button("Download reviewed track JSON",json.dumps(track.export(),allow_nan=False),
                           "section-track.json","application/json",key="track_download_"+rev)
        if opposite is not None:
            checked_export(st,track,opposite,rev)


def checked_export(st, track, opposite, rev):
    from .io.track_exchange import prepare
    st.markdown("#### Open surface checks")
    st.caption("Check both applied surfaces and export both lumina. Contact blocks the mesh ZIP.")
    formats = st.multiselect("Track mesh formats",["stl","vtp"],default=["stl"],key="track_formats")
    if not st.button("Check and prepare track ZIP",disabled=not formats,key="check_"+rev):
        return
    try:
        data,report = prepare(track,opposite,formats,paired=True)
    except (ValueError,RuntimeError,ImportError,OSError) as exc:
        st.error(f"Track ZIP unavailable. {exc}")
        return
    q = report["active_quality"]
    st.write(f'{q["triangles"]} triangles · {q["boundary_loops"]} open ends · '
             f'minimum mean ratio {q["minimum_mean_ratio"]:.4f} · worst face {q["worst_face"]}')
    for group in ("checks","stl_checks"):
        for name,result in report.get(group,{}).items():
            if result["contact_pairs"]:
                intervals = sorted({track.first+face//report["faces_per_interval"]
                                    for pair in result["first_face_pairs"] for face in pair})
                st.error(f'{group} / {name}: {result["contact_pairs"]} contact pairs. '
                         f'Inspect intervals starting at stations {intervals}. '
                         f'First face pairs {result["first_face_pairs"]}')
    if report["overlap_stations"]:
        st.error(f'Overlapping sections at stations {report["overlap_stations"]}')
    if data is None:
        st.warning("Mesh download blocked. Review the indicated sections and face IDs.")
        st.download_button("Download failed check report",json.dumps(report,allow_nan=False),
                           "track-checks.json","application/json",key="track_fail_"+rev)
        return
    st.success("No contacts detected. Both ends remain open.")
    st.download_button("Download checked track ZIP",data,"section-track.zip",
                       "application/zip",key="track_zip_"+rev)
