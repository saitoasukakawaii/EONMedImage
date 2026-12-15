"""Local interactive dissection sections on a reviewed centerline."""
import json
from zipfile import BadZipFile

import numpy as np

from .vascular.section_explorer import Explorer, outline, series
from .vascular.section_profile import REQUIRED, OPTIONAL

NAMES = REQUIRED + OPTIONAL
COLORS = dict(zip(NAMES, ("#20b5ac", "#ed8253", "#9f80d9", "#f6cc58")))


def title(name):
    return name.replace("_", " ").title()


def scene(view, index, visible, opacity):
    import plotly.graph_objects as go
    fig = go.Figure()
    for name, mesh in view.surfaces().items():
        if name not in visible:
            continue
        p, f = mesh.points, mesh.faces
        fig.add_mesh3d(x=p[:,0], y=p[:,1], z=p[:,2], i=f[:,0], j=f[:,1], k=f[:,2],
                       color=COLORS[name], opacity=opacity, name=title(name), showlegend=True,
                       hoverinfo="name")
    for points, name, color in [(view.path.points, "Centerline", "#7888ad"),
                                (outline(view.report,index), "Section", "#dc4864")]:
        fig.add_scatter3d(x=points[:,0], y=points[:,1], z=points[:,2], mode="lines",
                          line=dict(width=6, color=color), name=name)
    x,y,z = view.path.points[index]
    fig.add_scatter3d(x=[x],y=[y],z=[z],mode="markers",marker=dict(size=6,color="#dc4864"),
                      name=f"Station {index}")
    fig.update_layout(scene=dict(aspectmode="data",xaxis_title="L (mm)",yaxis_title="P (mm)",
                                 zaxis_title="S (mm)"), height=445, margin=dict(l=0,r=0,b=0,t=0),
                      legend=dict(orientation="h"), uirevision="vessel-section")
    return fig


def chart(report, index, metric):
    import plotly.graph_objects as go
    fig = go.Figure()
    arc = [row["arc_length_mm"] for row in report["stations"]]
    for name in report["supplied_labels"]:
        fig.add_scatter(x=arc, y=series(report,name,metric), name=title(name),
                        line=dict(color=COLORS[name]), mode="lines+markers", connectgaps=False)
    fig.add_vline(x=arc[index], line_color="#dc4864", line_dash="dot")
    fig.update_layout(xaxis_title="Path distance (mm)", height=295, margin=dict(t=15,b=15),
                      yaxis_title="Area (mm²)" if metric=="area_mm2" else "Equivalent diameter (mm)",
                      legend=dict(orientation="h"))
    return fig


def section_image(plane):
    palette = np.array([[22,32,49]]+[list(bytes.fromhex(COLORS[k][1:])) for k in NAMES],
                       dtype=np.uint8)
    return palette[plane]


def render(st):
    st.subheader("Vessel section explorer")
    st.caption("Load a reviewed section-profile JSON specification. Changes stay in this session. "
               "Reload to refresh local files. Keep exported anatomy in controlled storage.")
    key = "vessel_explorer"
    track_key = "vx_track"
    path = st.text_input("Local section-profile specification", key="vx_spec")
    if not st.checkbox("I reviewed the local masks, selected path and permissions.", key="vx_review"):
        st.session_state.pop(key,None)
        st.session_state.pop(track_key,None)
        return
    if st.button("Load section profile",key="vx_load"):
        st.session_state.pop(key,None)
        st.session_state.pop(track_key,None)
        try:
            view = Explorer(path)
            st.session_state[key] = (path,view)
            for widget in ("vx_station","vx_visible","vx_du","vx_dv"):
                st.session_state.pop(widget,None)
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,RuntimeError,
                OSError,OverflowError,BadZipFile) as exc:
            st.error(f"Cannot load the reviewed inputs ({type(exc).__name__}). Check masks, path and sampling limits.")
            return
    session = st.session_state.get(key)
    if not session or session[0] != path:
        return
    try:
        import plotly.graph_objects
    except ImportError:
        st.error("Install eonmedimage[gui] to inspect sections.")
        return
    view = session[1]
    index = st.slider("Station", 0, len(view.path.points)-1, 0, key="vx_station")
    with st.expander("Propose a centerline adjustment"):
        st.caption("Shift one vertex along the current section axes. This recomputes all frames. "
                   "The new point can leave the labelled lumen. Inspect all warnings.")
        a,b = st.columns(2)
        du = a.number_input("Shift along u (mm)", value=0., step=.1, key="vx_du")
        dv = b.number_input("Shift along v (mm)", value=0., step=.1, key="vx_dv")
        apply, undo, reset = st.columns(3)
        try:
            if apply.button("Apply shift", key="vx_apply"):
                view.move(index,du,dv)
            if undo.button("Undo shift", disabled=not view.history, key="vx_undo"):
                view.undo()
            if reset.button("Reset path", disabled=not view.history, key="vx_reset"):
                view.reset()
        except (ValueError, OverflowError) as exc:
            st.error(str(exc))
    if view.history:
        st.warning("Unreviewed centerline proposal. Stored source files are unchanged.")
    if track_key in st.session_state and st.session_state[track_key]["track"].path is not view.path:
        st.session_state.pop(track_key)
        st.warning("Path changed. Previous contour track cleared.")
    if st.checkbox("Edit and propagate lumen contours", key="vx_tracks"):
        from .track_panel import render as render_track
        render_track(st,view,track_key,section_image)
    report = view.report
    row = report["stations"][index]
    invalid = sum(r["status"] != "ok" for r in report["stations"])
    a,b,c = st.columns(3)
    a.metric("Path distance", f'{row["arc_length_mm"]:.2f} mm')
    b.metric("Invalid sections", f'{invalid} / {len(report["stations"])}')
    fraction = row["measurements"]["true_lumen_fraction_of_labelled_lumina"] if row["measurements"] else None
    c.metric("True lumen / labelled lumina", "—" if fraction is None else f"{fraction:.1%}")
    names = report["supplied_labels"]
    visible = st.multiselect("3D anatomy", names, default=names, format_func=title,key="vx_visible")
    opacity = st.slider("Surface opacity", .05, 1., .35, .05,key="vx_alpha")
    left,right = st.columns([3,2])
    try:
        left.plotly_chart(scene(view,index,visible,opacity),key="vx_scene")
    except (ValueError,RuntimeError) as exc:
        left.warning(f"3D surface unavailable. {exc}")
    with right:
        if row["status"] != "ok":
            st.warning("No measurements. " + row["status"].replace("_"," "))
        if index in view.planes:
            st.image(section_image(view.planes[index]), width=340,
                     caption=f"Right +u · down +v · {view.step:g} mm per sample")
            legend = " &nbsp; ".join(
                f'<span style="color:{COLORS[name]}">■</span> {title(name)}' for name in names)
            st.markdown(legend, unsafe_allow_html=True)  # fixed names and palette only
        if row["flags"]:
            st.warning(", ".join(f.replace("_"," ") for f in row["flags"]))
        if row["measurements"]:
            st.dataframe([{"Region": title(name), "Area (mm²)": item["area_mm2"],
                           "Eq. Ø (mm)": item["equivalent_diameter_mm"],
                           "Components": item["components_4_connected"]}
                          for name,item in row["measurements"]["labels"].items()
                          if item is not None], hide_index=True)
        st.caption("Center LPS (mm) " + str(np.round(row["origin_lps_mm"],3).tolist()))
    metric = st.radio("Profile", ["area_mm2","equivalent_diameter_mm"], horizontal=True,
                      format_func=lambda x: "Area" if x=="area_mm2" else "Equivalent diameter")
    st.plotly_chart(chart(report,index,metric), key="vx_profile")
    st.caption("Gaps indicate invalid sections. Zero means no samples of a supplied label. "
               "The 3D visibility controls do not change measurements.")
    st.download_button("Download inspection JSON", json.dumps(view.export(), allow_nan=False),
                       "section-inspection.json","application/json",key="vx_download")
    from .surface_download import render as download
    download(st, view.masks, visible, "vx_mesh", section=True)
