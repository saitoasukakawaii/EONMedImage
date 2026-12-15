"""Interactive station correction in the existing section explorer."""
from base64 import b64encode
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from .vascular.contours import signed_area
from .vascular.section_track import SectionTrack


def preview(track, j):
    import plotly.graph_objects as go
    p, f = track.mesh.points, track.mesh.faces
    fig = go.Figure()
    fig.add_mesh3d(x=p[:,0],y=p[:,1],z=p[:,2],i=f[:,0],j=f[:,1],k=f[:,2],
                   color="#28b6b1",opacity=.55,hoverinfo="skip")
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
    if st.button("Trace sections",key="track_create"):
        try:
            track = SectionTrack(view,name,first,last)
        except ValueError as exc:
            st.error(str(exc))
            return
        state = dict(track=track,revision=uuid4().hex,station=None)
        st.session_state[key] = state
        st.session_state.pop("track_index",None)
    if not state:
        return
    track = state["track"]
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
    left,right = st.columns(2)
    with left:
        rgb = image(view.planes[index])
        component = declare_component("eon_section_track",path=str(Path(__file__).with_name("track_static")))
        event = component(rgb=b64encode(rgb.tobytes()).decode(),side=len(rgb),span=len(rgb)*view.step,
                          revision=rev,ring=track.rings[j].tolist(),source=track.base[j].tolist(),
                          key="track_canvas",default=None)
        uv = track.rings[j]
        if isinstance(event,dict) and event.get("revision")==rev:
            uv = event.get("points")
        a,b = st.columns(2)
        apply = a.button("Apply and propagate",key="track_apply_"+rev)
        undo = b.button("Undo propagation",disabled=not track.history,key="track_undo")
        pin = st.button("Pin original contour here",key="track_pin_"+rev)
        if apply or undo or pin:
            try:
                if apply or pin:
                    track.edit(index,track.base[j] if pin else uv)
                else:
                    track.undo()
            except (ValueError,TypeError) as exc:
                st.warning(f"Track unchanged. {exc}")
            else:
                state["revision"] = uuid4().hex
                st.rerun()
    with right:
        st.plotly_chart(preview(track,j),key="track_mesh")
    st.write(f"Applied area {signed_area(track.rings[j]):.2f} mm² · "
             f"source polygon {signed_area(track.base[j]):.2f} mm² · "
             f"anchors {sorted(i+first for i in track.anchors)}")
    st.caption("Preview and download use applied rings only. The original masks and profile below stay "
               "unchanged. Open ends. The inspection JSON is available independently of mesh checks.")
    if isinstance(event,dict) and event.get("revision")==rev and uv!=track.rings[j].tolist():
        st.info("Apply or revert the pending handles before download.")
        return
    if st.checkbox("I reviewed all applied rings and the open surface.",key="track_review_"+rev):
        st.download_button("Download reviewed track JSON",json.dumps(track.export(),allow_nan=False),
                           "section-track.json","application/json",key="track_download_"+rev)
        checked_export(st,view,track,rev)


def checked_export(st, view, track, rev):
    from .io.track_exchange import prepare
    other = "false_lumen" if track.name=="true_lumen" else "true_lumen"
    st.markdown("#### Open surface checks")
    st.caption(f"Check both surfaces against self-intersection and each other. The comparison uses "
               f"the original {other.replace('_',' ')} over the same stations. Contact blocks mesh "
               "export. The inspection JSON above is separate.")
    formats = st.multiselect("Track mesh formats",["stl","vtp"],default=["stl"],key="track_formats")
    if not st.button("Check and prepare track ZIP",disabled=not formats,key="check_"+rev):
        return
    try:
        opposite = SectionTrack(view,other,track.first,track.last)
        data,report = prepare(track,opposite,formats)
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
