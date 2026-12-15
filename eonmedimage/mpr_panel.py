"""Local linked MPR views; no upload or clinical interpretation."""
from zipfile import BadZipFile

import numpy as np

from .io.volume import read_volume
from .mpr import reformat, rotation_basis, preview_rgb, pixel_info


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
        data = reformat(image,center,half_width_mm=width,pixel_step_mm=step,
                        basis_lps=rotation_basis(angles),overlay=overlay)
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
    st.json(pixel_info(data,int(view),int(row),int(col)))
    if overlay is not None:
        from .surface_panel import render as render_surfaces
        render_surfaces(st, overlay, data, "mpr3d")
