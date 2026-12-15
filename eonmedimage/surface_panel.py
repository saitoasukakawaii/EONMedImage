"""Local Plotly view shared by the MPR and label editing panels."""
import json
import numpy as np

from .label_editor import fingerprint
from .surface_preview import reconstruct, clip_display, plane_frames, MAX_LABELS

COLORS = ("#27b7aa", "#f18b57", "#7f90ef", "#d79b21", "#cb75bd", "#7fc552", "#36a4e3", "#e66472")


def figure(layers, styles, mpr, plane=None, sign=1, frames=True):
    import plotly.graph_objects as go
    fig = go.Figure()
    center = mpr["center_lps_mm"]
    for label, (mesh, _) in layers.items():
        color, opacity = styles[label]
        p, f = mesh.points, mesh.faces
        if plane is not None:
            p, f = clip_display(mesh, center, sign*mpr["pixel_to_lps"][plane,:3,2])
        if len(f):
            fig.add_mesh3d(x=p[:,0], y=p[:,1], z=p[:,2], i=f[:,0], j=f[:,1], k=f[:,2],
                           color=color, opacity=opacity, name=f"Label {label}", showlegend=True,
                           hovertemplate="L %{x:.2f} · P %{y:.2f} · S %{z:.2f} mm")
    if frames:
        for i, points in enumerate(plane_frames(mpr)):
            fig.add_scatter3d(x=points[:,0], y=points[:,1], z=points[:,2], mode="lines",
                              line=dict(width=5 if plane == i else 2,
                                        color=("#db6174","#2db598","#589ef3")[i]),
                              name=str(mpr["view_names"][i]), hoverinfo="skip")
    fig.add_scatter3d(x=[center[0]], y=[center[1]], z=[center[2]], mode="markers",
                      marker=dict(size=4,color="#f9c949"), name="MPR center")
    fig.update_layout(scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.95,y=1.95,z=1.95)),
                      xaxis_title="L (mm)",
                      yaxis_title="P (mm)", zaxis_title="S (mm)"), height=560,
                      margin=dict(l=0,r=0,t=0,b=0), legend=dict(orientation="h"),
                      uirevision="lps-preview")
    return fig


def render(st, volume, mpr, prefix):
    if not st.checkbox("Show 3D segmentation", key=prefix+"_show"):
        return
    if volume.data.size > 8_000_000:
        st.warning("Select a smaller region for the 3D preview (8 million voxels maximum).")
        return
    ids = [str(int(i)) for i in np.unique(volume.data).tolist() if i]
    if not ids or len(ids) > 256:
        st.info("Preview requires 1–256 foreground label IDs in the volume.")
        return
    previous = st.session_state.get(prefix+"_ids", [])
    if any(i not in ids for i in previous):
        st.session_state[prefix+"_ids"] = [i for i in previous if i in ids] or ids[:3]
    selected = st.multiselect("Visible labels", ids, default=ids[:min(3,MAX_LABELS)],
                              max_selections=MAX_LABELS, key=prefix+"_ids")
    if not selected:
        return
    styles = {}
    for item in selected:
        left, right = st.columns([1,3])
        color = left.color_picker("Label "+item, COLORS[ids.index(item)%len(COLORS)],
                                  key=prefix+"_color_"+item)
        opacity = right.slider("Opacity · "+item, 0., 1., .8, .05, key=prefix+"_alpha_"+item)
        styles[int(item)] = (color, opacity)
    # Large slice outlines can otherwise shrink a small anatomy to a few pixels.
    field = 2*float(mpr["offset_mm"][-1])
    extent = float(np.max(volume.spatial.spacing * volume.shape))
    frames = st.checkbox("Show MPR plane outlines", field <= 2*extent, key=prefix+"_frames",
                         help="Turn off to fit the selected surfaces and shared center.")
    options = ["None"] + list(map(str, mpr["view_names"]))
    cut = st.selectbox("Cut through shared center", options, key=prefix+"_cut")
    plane = options.index(cut)-1 if cut != "None" else None
    reverse = st.checkbox("Reverse cut", disabled=plane is None, key=prefix+"_reverse")
    try:
        layers = reconstruct(volume, list(styles))
        fig = figure(layers, styles, mpr, plane, -1 if reverse else 1, frames)
    except ImportError:
        st.error("Install eonmedimage[gui] for Plotly 3D display.")
        return
    except (ValueError, RuntimeError) as exc:
        st.warning(str(exc))
        return
    if not any(trace.type == "mesh3d" for trace in fig.data):
        st.info("All selected surfaces are outside the retained half-space.")
    import inspect
    sizing = ({"width":"stretch"} if "width" in inspect.signature(st.plotly_chart).parameters
              else {"use_container_width":True})
    st.plotly_chart(fig, **sizing, key=prefix+"_plot",
                    config={"displaylogo":False, "toImageButtonOptions":{"format":"png","scale":2}})
    rows = [stats for _,stats in layers.values()]
    st.caption("Full labels before display clipping. Volume uses voxel counts. Area includes "
               "artificial closure at the image boundary. Use the plot camera for PNG.")
    if any(r["touches_border"] for r in rows):
        st.warning("One or more labels touch the image boundary. Anatomy may be truncated.")
    st.dataframe(rows, hide_index=True)
    report = dict(schema="eonmedimage.surface-preview.v1", status="unreviewed",
                  label_volume_sha256=fingerprint(volume), coordinate_system="LPS", full_labels=rows, spatial=volume.spatial.to_dict(),
                  shape_xyz=list(volume.shape), center_lps_mm=mpr["center_lps_mm"].tolist())
    st.download_button("Download full-label measurements", json.dumps(report, allow_nan=False, indent=2),
                       "surface-preview.json", "application/json", key=prefix+"_download")
    from .surface_download import render as download
    download(st, volume, list(styles), prefix)
