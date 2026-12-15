"""Local interactive label editing, using the existing MPR renderer."""
from uuid import uuid4

import numpy as np

from .io.volume import read_volume
from .label_editor import LabelSession, MAX_VOXELS, save_proposal, verify_proposal
from .mpr import reformat,preview_rgb,pixel_info


def render(st):
    st.subheader("Local segmentation editor")
    st.caption("Guarded 3D brushes change only the specified old label. "
               "Use shared LPS coordinates; proposals remain unreviewed.")
    source=st.text_input("Local original label volume",key="le_source")
    image_path=st.text_input("Local aligned intensity volume",key="le_image")
    allowed=st.text_input("Allowed integer label IDs (space-separated)",value="0 1 2 3 4 5",key="le_allowed")
    budget=int(st.number_input("Cumulative voxel edit budget",min_value=1,max_value=1000000,
                               value=100000,key="le_budget"))
    review=st.checkbox("I reviewed local file permissions and the label dictionary.",key="le_review")
    key="medimg_label_session"
    if not review:
        st.session_state.pop(key,None)
        return
    identity=(source,image_path,allowed,budget)
    restore=st.text_input("Existing unreviewed proposal NPZ (optional resume)",key="le_restore")
    load=st.button("Load new edit session",key="le_load")
    resume=st.button("Resume verified proposal",key="le_resume",disabled=not bool(restore))
    if load or resume:
        try:
            labels=read_volume(source,"label")
            image=read_volume(image_path)
            if (image.data.size>MAX_VOXELS or image.shape!=labels.shape
                    or not image.spatial.same(labels.spatial)):
                raise ValueError("aligned bounded intensity and label volumes required")
            allowed_ids=[int(x) for x in allowed.split()]
            if resume:
                session=verify_proposal(labels,restore)
                receipt=session.report()
                if receipt["allowed_labels"]!=[str(x) for x in sorted(set(allowed_ids))] or receipt["max_edits"]!=budget:
                    raise ValueError("resume policy differs from the saved proposal")
                if len(set(allowed_ids))!=len(allowed_ids):
                    raise ValueError("duplicate allowed labels")
            else:
                session=LabelSession(labels,allowed_ids,max_edits=budget)
            st.session_state[key]=(identity,image,session)
            st.session_state["pick_session"]=uuid4().hex
        except (ValueError,OSError,TypeError,RuntimeError,KeyError,OverflowError) as exc:
            st.session_state.pop(key,None)
            st.error(f"Cannot load local edit session: {type(exc).__name__}.")
            return
    current=st.session_state.get(key)
    if current is None:
        return
    if current[0]!=identity:
        st.warning("Source or edit policy changed. Load a new session before editing.")
        return
    _,image,session=current
    default=image.spatial.world((np.asarray(image.shape)-1)/2)
    picking=st.checkbox("Pick brush center on a 3D surface",key="le_pick")
    target=None
    if picking:
        from .picker_panel import render as render_picker
        target=render_picker(st,session)
        raw=""
    else:
        st.session_state.pop("pick_identity",None)
        raw=st.text_input("Shared LPS center x y z (mm; blank = image center)",key="le_center")
    radius=float(st.number_input("Brush radius (mm)",min_value=.01,max_value=1000.,
                                 value=1.,key="le_radius"))
    if picking:
        old=target["label"] if target else None
        if target:
            st.caption(f"Only voxels with label {old} can change.")
    else:
        old=st.text_input("Change only old label",value="0",key="le_old")
    erase=st.checkbox("Eraser · set matching voxels to 0",key="le_erase")
    new="0" if erase else st.text_input("To new label",value="1",key="le_new")
    try:
        center=[float(x) for x in raw.split()] if raw.strip() else default.tolist()
        if target:
            center=target["center_lps_mm"]
        stroke=target and target.get("indices_xyz")
        blocked=picking and target is None
        if stroke:
            try:
                preview=session.stroke(stroke,radius,int(old),int(new),preview=True)
                st.info(f"Stroke preview · {len(stroke)} centers · {preview['changed_voxels']} unique voxels · {old} → {new}")
                if preview["clipped_at_voxel_centers"]:
                    st.warning("Brush reaches beyond the image boundary.")
            except (ValueError,OverflowError) as exc:
                st.warning(str(exc))
                blocked=True
        if st.button("Apply guarded 3D brush",key="le_apply",disabled=blocked):
            if stroke:
                session.stroke(stroke,radius,int(old),int(new))
            else:
                session.brush(center,radius,int(old),int(new))
            if picking: st.rerun()
        if st.button("Undo stroke",key="le_undo",disabled=not session.can_undo):
            session.undo()
            if picking: st.rerun()
        if st.button("Redo stroke",key="le_redo",disabled=not session.can_redo):
            session.redo()
            if picking: st.rerun()
    except (ValueError,TypeError,OverflowError) as exc:
        st.error(str(exc))
    try:
        width=st.number_input("Preview half width (mm)",value=20.,key="le_width")
        step=st.number_input("Preview pixel step (mm)",value=1.,key="le_step")
        low=st.number_input("Window minimum",value=-100.,key="le_low")
        high=st.number_input("Window maximum",value=500.,key="le_high")
        highlight=st.text_input("Highlight positive label (optional)",value="1",key="le_highlight")
        current_labels=session.volume()
        data=reformat(image,center,half_width_mm=width,pixel_step_mm=step,overlay=current_labels)
        views=[preview_rgb(data,i,low,high,label_id=int(highlight) if highlight.strip() else None)
               for i in range(3)]
        for i,col in enumerate(st.columns(3)):
            col.image(views[i],caption=str(data["view_names"][i]))
        mid=data["valid"].shape[1]//2
        st.json(pixel_info(data,0,mid,mid))
        from .surface_panel import render as render_surfaces
        render_surfaces(st, current_labels, data, "edit3d")
    except (ValueError,TypeError,RuntimeError,OverflowError,UnboundLocalError) as exc:
        st.error(f"Invalid preview: {type(exc).__name__}.")
    report=session.report()
    st.json(report)
    output=st.text_input("New unreviewed proposal NPZ",key="le_output")
    if st.button("Save and verify proposal",key="le_save"):
        try:
            if not output:
                raise ValueError("new output required")
            # Verify against the current on-disk original, not merely a cache.
            original=read_volume(source,"label")
            from .label_editor import fingerprint
            if fingerprint(original)!=report["source_sha256"]:
                raise ValueError("source changed after session was loaded")
            save_proposal(session,output)
            verify_proposal(original,output)
            st.success("Unreviewed proposal saved and replay verified. Separate anatomical review required.")
        except (ValueError,OSError,TypeError,KeyError,RuntimeError) as exc:
            st.error(f"Proposal failed: {type(exc).__name__}.")
