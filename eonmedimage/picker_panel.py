"""Session-bound Streamlit component. Mesh data stays in the local workbench."""
from base64 import b64encode
from pathlib import Path
from uuid import uuid4
import numpy as np
from .surface_pick import pick, pick_stroke, view_geometry
from .surface_preview import reconstruct


def render(st, session):
    volume = session.volume()
    ids = [str(int(x)) for x in np.unique(volume.data) if x]
    if not ids:
        st.info("No foreground surface. Undo or use the manual brush.")
        return None
    selected = st.selectbox("Surface to pick and change", ids, key="pick_label")
    label = int(selected)
    try:
        mesh = reconstruct(volume,[label])[label][0]
    except (ValueError, RuntimeError) as exc:
        st.warning(str(exc))
        return None
    drawing = st.checkbox("Draw continuous stroke",key="le_draw")
    report = session.report()
    current = (st.session_state["pick_session"],len(report["events"]),selected,drawing,report["result_sha256"])
    if current != st.session_state.get("pick_identity"):
        st.session_state["pick_identity"] = current
        st.session_state["pick_revision"] = uuid4().hex
    revision = st.session_state["pick_revision"]
    return pick_point(st,volume,mesh,label,revision,key="pick_canvas",purpose="brush",drawing=drawing)


def pick_point(st, volume, mesh, label, revision, *, key, purpose, drawing=False):
    from streamlit.components.v1 import declare_component
    center, radius = view_geometry(mesh)
    vertices = ((mesh.points-center)/radius).astype("<f4")
    component = declare_component("eon_surface_picker",path=str(Path(__file__).with_name("picker_static")))
    event = component(vertices=b64encode(vertices.tobytes()).decode(),
                      faces=b64encode(mesh.faces.astype("<u4").tobytes()).decode(),
                      revision=revision, drawing=drawing, key=key, default=None)
    if not isinstance(event,dict) or event.get("revision") != revision:
        if drawing:
            st.caption("Drag to trace one stroke. Release to preview, then apply. Shift-drag rotates.")
            return None
        st.caption("Pick a surface point to enable the guarded brush. Check the slice previews before applying."
                   if purpose=="brush" else "Click the surface, then assign the selected voxel to a seed.")
        return None
    try:
        result = (pick_stroke if drawing else pick)(volume, mesh, label, revision, event)
    except ValueError as exc:
        st.warning(str(exc))
        return None
    hit = np.round(result["hit_lps_mm"],4).tolist()
    target = np.round(result["center_lps_mm"],4).tolist()
    st.caption(f"Surface hit {hit} → {purpose} center {target} LPS mm · "
               f"voxel {result['index_xyz']} · offset {result['snap_mm']:.4f} mm")
    return result
