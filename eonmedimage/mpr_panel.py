"""Local linked MPR views; no upload or clinical interpretation."""
from zipfile import BadZipFile

import numpy as np

from .io.volume import read_volume
from .mpr import reformat, rotation_basis, preview_rgb, pixel_info, depth_profile
from .slab import MAX_DEPTH_SAMPLES, MAX_SAMPLES


PROJECTIONS = {"single": "Single slice", "mip": "Maximum (MIP)",
               "minip": "Minimum (MinIP)", "mean": "Mean"}


def _inspect_peak(st, point, side):
    """Update linked controls before Streamlit renders their widgets again."""
    st.session_state["mpr_center"] = " ".join(map(str, point))
    st.session_state["mpr_projection"] = "single"
    st.session_state[f"mpr_row_{side}"] = side // 2
    st.session_state[f"mpr_col_{side}"] = side // 2


def _profile_chart(offsets, values, info):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_scatter(x=offsets, y=values, mode="lines+markers", connectgaps=False,
                    line=dict(color="#20a59e"), name="Intensity",
                    hovertemplate="%{x:.4g} mm · %{y:.6g}<extra></extra>")
    fig.add_vline(x=0, line_dash="dot", line_color="#929bad")
    if info["peak_offset_mm"] is None:
        fig.add_hline(y=info["intensity"], line_dash="dash", line_color="#ed8253",
                      annotation_text="Mean")
    else:
        fig.add_scatter(x=[info["peak_offset_mm"]], y=[info["intensity"]],
                        mode="markers", marker=dict(size=11, color="#ed8253"),
                        name=PROJECTIONS[info["projection"]])
    fig.update_layout(xaxis_title="Signed distance from center plane (mm)",
                      xaxis_range=[1.05*offsets[0], 1.05*offsets[-1]], yaxis_title="Intensity",
                      height=270, margin=dict(t=10, b=10), showlegend=False)
    return fig


def _inspect_slab(st, image, data, pixel, info):
    st.caption(f'{info["valid_count"]} of {info["sample_count"]} depth samples in bounds. '
               "The LPS point at zero depth lies on the center plane.")
    if not info["valid"]:
        return
    if info["peak_lps_mm"] is not None:
        st.button("Open peak in linked single slices", key="mpr_peak_jump",
                  on_click=_inspect_peak, args=(st, info["peak_lps_mm"], data["valid"].shape[1]))
    try:
        values = depth_profile(image, data, *pixel)
        fig = _profile_chart(data["depth_offsets_mm"], values, info)
        st.plotly_chart(fig, key="mpr_depth_profile")
    except ImportError:
        st.warning("Install eonmedimage[gui] to plot depth profiles.")
    except (ValueError, RuntimeError, OverflowError):
        st.warning("The depth profile is unavailable for this pixel.")


def render(st):
    st.subheader("Linked multiplanar reformat (MPR)")
    st.caption("All three planes share one physical LPS center and square pixel spacing. "
               "Enter a common center to move all views. Oblique rotation is Rz Ry Rx in LPS.")
    source = st.text_input("Local intensity volume",key="mpr_source")
    overlay_path = st.text_input("Local aligned label volume (optional)",key="mpr_overlay")
    reviewed = st.checkbox("I reviewed the local inputs and have permission to inspect them.",
                           key="mpr_reviewed")
    if not source or not reviewed:
        return
    try:
        image = read_volume(source)
        overlay = read_volume(overlay_path,"label") if overlay_path else None
        default = image.spatial.world((np.asarray(image.shape)-1)/2)
        raw_center = st.text_input("Shared LPS center x y z (mm; blank = image center)",key="mpr_center")
        center = [float(x) for x in raw_center.split()] if raw_center.strip() else default
        raw_angles = st.text_input("Yaw pitch roll (degrees; blank = 0 0 0)",key="mpr_angles")
        angles = [float(x) for x in raw_angles.split()] if raw_angles.strip() else [0,0,0]
        width = st.number_input("Half width (mm)",value=40.,key="mpr_width")
        step = st.number_input("Pixel step (mm)",value=1.,key="mpr_step")
        projection = st.radio("Projection", list(PROJECTIONS), format_func=PROJECTIONS.get,
                              horizontal=True, key="mpr_projection")
        slab = {}
        if projection != "single":
            left, right = st.columns(2)
            thickness = left.number_input("Slab thickness (mm)", value=10., step=.5,
                                          key="mpr_slab_thickness")
            spacing = right.number_input("Maximum depth step (mm)", value=float(min(image.spatial.spacing)),
                                         step=.1, format="%.4f", key="mpr_slab_step",
                                         help=f"Up to {MAX_DEPTH_SAMPLES} depths per ray and "
                                              f"{MAX_SAMPLES:,} total samples across all views. "
                                              "Increase the step or reduce the slab thickness to sample less.")
            if thickness <= 0 or spacing <= 0:
                st.error("Slab thickness and maximum depth step must be positive.")
                return
            slab = dict(projection=projection, slab_thickness_mm=thickness, slab_step_mm=spacing)
        data = reformat(image,center,half_width_mm=width,pixel_step_mm=step,
                        basis_lps=rotation_basis(angles),overlay=overlay,**slab)
        if slab:
            offsets = data["depth_offsets_mm"]
            st.caption(f"{len(offsets)} samples per ray at {offsets[1]-offsets[0]:.5g} mm spacing. "
                       "Only in-bounds samples contribute. Partial rays cross the image boundary.")
            if overlay is not None:
                st.caption("Labels come from the center plane only, where in bounds." if projection == "mean"
                           else "Each label comes from the depth of its pixel's intensity extremum.")
        if not data["valid"].any():
            st.warning("All requested views lie outside the image support.")
            low,high = -1.,1.
        else:
            low,high = (float(x) for x in np.percentile(data["intensity"][data["valid"]],[2,98]))
            if low >= high:
                pad = max(.5,abs(low)*1e-6)
                low,high = low-pad,high+pad
        low = st.number_input("Window minimum",value=low,key="mpr_low")
        high = st.number_input("Window maximum",value=high,key="mpr_high")
        label = None
        if overlay is not None:
            raw = st.text_input("Highlight exact positive label ID (optional)",key="mpr_label")
            if raw.strip():
                label = int(raw)
        images = [preview_rgb(data,i,low,high,label_id=label) for i in range(3)]
    except (ValueError,OSError,TypeError,KeyError,RuntimeError,OverflowError,BadZipFile) as exc:
        st.error(f"Invalid local MPR inputs: {type(exc).__name__}.")
        return
    cols = st.columns(3)
    for i,col in enumerate(cols):
        if slab:
            caption = f"{data['view_names'][i]} · {PROJECTIONS[projection]} · {thickness:g} mm"
            col.image(images[i], caption=caption, width=360)
            counts = data["valid_count"][i]
            full = np.count_nonzero(counts == len(offsets))
            partial = np.count_nonzero(counts) - full
            col.caption(f"Full {full:,} · partial {partial:,} · outside {counts.size-full-partial:,}")
        else:
            col.image(images[i],caption=f"{data['view_names'][i]} plane (rotated basis)")
        # Explicit physical direction vectors avoid incorrect fixed anatomical
        # labels after oblique rotation or a reflected source orientation.
        a = data["pixel_to_lps"][i,:3,:3]
        col.caption(f"Right LPS: {np.round(a[:,0]/step,3).tolist()}; "
                    f"down LPS: {np.round(a[:,1]/step,3).tolist()}")
    st.caption("Yellow: shared-center crosshair; magenta: outside voxel-center support; "
               "cyan: selected label. Display is research-only.")
    st.json({"shared_center_lps_mm":data["center_lps_mm"].tolist(),
             "valid_pixels_per_view":data["valid"].sum(axis=(1,2)).tolist()})
    view = st.selectbox("Inspect plane",list(range(3)),format_func=lambda i:str(data["view_names"][i]))
    side = data["valid"].shape[1]
    row = st.slider("Pixel row",0,side-1,side//2,key=f"mpr_row_{side}")
    col = st.slider("Pixel column",0,side-1,side//2,key=f"mpr_col_{side}")
    pixel = (int(view), int(row), int(col))
    info = pixel_info(data, *pixel)
    if slab:
        _inspect_slab(st, image, data, pixel, info)
    st.json(info)
    if overlay is not None:
        from .surface_panel import render as render_surfaces
        render_surfaces(st, overlay, data, "mpr3d")
