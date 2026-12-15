"""Local planar contour review and linked 3D inspection."""
from base64 import b64encode
import json
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile
import numpy as np

from .surface_preview import reconstruct
from .vascular.tear_editor import TearEditor, SIDE


def scene(editor,name,points):
    import plotly.graph_objects as go
    fig = go.Figure()
    row = editor.row(name)
    for mask,color,opacity,title in ((editor.tl,"#23ac9f",.14,"True lumen"),
            (editor.fl,"#e8744e",.14,"False lumen"),(editor.masks[name],"#f2c249",.9,"Selected tear")):
        mesh = reconstruct(mask,[1])[1][0]
        p,f = mesh.points,mesh.faces
        fig.add_mesh3d(x=p[:,0],y=p[:,1],z=p[:,2],i=f[:,0],j=f[:,1],k=f[:,2],
                       color=color,opacity=opacity,name=title,showlegend=True,hoverinfo="name")
    def line(coords,label,color):
        x,y,z = np.asarray(coords).T
        fig.add_scatter3d(x=x,y=y,z=z,mode="lines",line=dict(color=color,width=6),name=label)
    if editor.path is not None:
        line(editor.path.points,"Centerline","#738bc0")
        projected = row["centerline"]["projected_lps_mm"]
        if projected is not None:
            line([projected,row["observed_centroid_lps_mm"]],"Projection","#b68ce0")
    if points is not None:
        line(np.vstack((points,points[0])),"Outline","#df365c")
    fig.update_layout(scene=dict(aspectmode="data",xaxis_title="L (mm)",yaxis_title="P (mm)",
                                 zaxis_title="S (mm)"),height=475,margin=dict(l=0,r=0,t=0,b=0),
                      legend=dict(orientation="h"),uirevision="tear")
    return fig


def draw(st,plane,revision,initial):
    from streamlit.components.v1 import declare_component
    component = declare_component("eon_tear_outline",path=str(Path(__file__).with_name("tear_static")))
    event = component(data=b64encode(plane.image.tobytes()).decode(),side=SIDE,
                      revision=revision,initial=initial,key="tear_canvas",default=None)
    if not isinstance(event,dict) or event.get("revision")!=revision:
        return initial
    pts = event.get("points")
    if not isinstance(pts,list) or len(pts)>256 or any(
        not isinstance(p,list) or len(p)!=2 or any(
            type(x) not in (int,float) or not 0<=x<=SIDE-1 for x in p) for p in pts):
        raise ValueError("Invalid drawing coordinates.")
    return pts


def render(st):
    st.subheader("Tear contour editor")
    st.caption("Start with reviewed tear and lumen masks. Draw on the centroid plane normal to the contact chord.")
    path = st.text_input("Local tear morphometry specification",key="te_spec")
    key = "te_session"
    if not st.checkbox("I reviewed the named masks and local file permissions.",key="te_gate"):
        st.session_state.pop(key,None)
        return
    if st.button("Load tear masks",key="te_load"):
        st.session_state.pop(key,None)
        try:
            st.session_state[key] = dict(path=path,editor=TearEditor(path),drafts={},active=None)
        except (ValueError,TypeError,KeyError,OSError,IndexError,AttributeError,RuntimeError,
                OverflowError,BadZipFile) as exc:
            st.error(f"Cannot load tear masks ({type(exc).__name__}). Check geometry and contact requirements.")
    state = st.session_state.get(key)
    if not state or path!=state["path"]:
        return
    editor = state["editor"]
    name = st.selectbox("Named tear",list(editor.masks),key="te_name")
    if state["active"]!=name:
        state.update(active=name,revision=uuid4().hex)
    row = editor.row(name)
    metrics = row["measurements"]
    if metrics:
        a,b,c = st.columns(3)
        a.metric("Mask volume",f'{metrics["volume_mm3"]:.3f} mm³')
        b.metric("True lumen contact",f'{metrics["tl_contact"]["area_mm2"]:.3f} mm²')
        c.metric("False lumen contact",f'{metrics["fl_contact"]["area_mm2"]:.3f} mm²')
    if row["flags"]:
        st.warning(", ".join(row["flags"]))
    if row["centerline"]:
        loc = row["centerline"]
        if loc["flags"]:
            st.warning(", ".join(loc["flags"]))
        if loc["arc_length_mm"] is not None:
            st.caption(f'Path station {loc["arc_length_mm"]:.2f} mm · offset {loc["distance_to_centerline_mm"]:.2f} mm')
    if editor.report["direct_tl_fl_contact_elsewhere"]:
        st.warning("Additional direct contact between the two lumen masks exists.")
    left,right = st.columns(2)
    points = None
    with left:
        try:
            plane = editor.plane(name)
            pixels = draw(st,plane,state["revision"],state["drafts"].get(name,[]))
            state["drafts"][name] = pixels
            st.caption(f"Gold = tear · teal = true lumen · orange = false lumen · purple = outside image. "
                       f"Display sampling {plane.step:.4f} mm, independent of source resolution.")
            if len(pixels)>=3:
                points,draft = plane.evaluate(pixels)
                st.write(f'Draft area {draft["area_mm2"]:.3f} mm² · perimeter {draft["projected_perimeter_mm"]:.3f} mm '
                         f'· equivalent diameter {draft["equivalent_circle_diameter_mm"]:.3f} mm')
                if st.button("Confirm reviewed outline for this tear",key="te_confirm"):
                    editor.confirm(name,pixels)
                    st.success("Confirmed for export. Source files are unchanged.")
        except ValueError as exc:
            st.warning(str(exc))
    saved = editor.row(name)["reviewed_planar_contour"]
    if saved:
        st.info(f'Confirmed area for this tear: {saved["area_mm2"]:.3f} mm². '
                "A new draft replaces it only on confirmation.")
        if points is None:
            points = np.asarray(editor.contours[name]["points_lps_mm"])
    with right:
        try:
            st.plotly_chart(scene(editor,name,points),key="te_scene")
        except (ImportError,RuntimeError,ValueError) as exc:
            st.warning(f"3D preview unavailable. {exc}")
    st.caption("Downloads contain confirmed outlines only. Contact areas and planar polygon area are "
               "separate geometric quantities. Neither estimates effective flow area.")
    st.download_button("Download tear inspection",json.dumps(editor.export(),allow_nan=False),
                       "tear-inspection.json","application/json",key="te_export")
    if editor.contours:
        spec = dict(editor.spec,contours=editor.contours)
        st.download_button("Download updated specification",json.dumps(spec,allow_nan=False,indent=2),
                           "tear-reviewed.json","application/json",key="te_updated")
