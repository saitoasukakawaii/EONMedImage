"""Optional local Streamlit orthogonal slice editor for candidate evidence."""

def render(st):
    import json
    from pathlib import Path
    from .ai_pipeline import review_editor as ed
    from .exchange.bundle import digest
    st.caption("Native voxel axes; not necessarily anatomical axial/coronal/sagittal. No automatic review.")
    original=st.text_input("Original candidate evidence directory")
    sha=st.text_input("Externally saved evidence SHA256")
    limit=int(st.number_input("Maximum source voxels",min_value=1,max_value=500000000,value=10000000))
    if not original or not sha:
        return
    try:
        image,labels,model=ed.load(original,sha,max_voxels=limit)
        ops_text=st.text_area("Guarded physical brush operations (JSON array)",value="[]",
             help='Each operation: center_lps_mm [x,y,z], radius_mm, from, to. Only matching old labels change.')
        budget=int(st.number_input("Maximum operation voxel edits",min_value=1,max_value=10000000,value=10000))
        ops=json.loads(ops_text)
        updated,report=ed.edit(labels,ops,{0,*model.labels},max_changed_voxels=budget) if ops else (labels,None)
        low=st.number_input("Intensity window minimum",value=-100.0)
        high=st.number_input("Intensity window maximum",value=500.0)
        cols=st.columns(3)
        for axis,col in enumerate(cols):
            with col:
                index=int(st.number_input(f"Native axis {axis} slice",min_value=0,max_value=image.shape[axis]-1,
                                         value=image.shape[axis]//2,key=f"slice{axis}-{sha}"))
                st.image(ed.overlay(image,updated,axis=axis,index=index,window=[low,high]))
        st.caption("Grid origin / spacing / direction (LPS mm)")
        st.json(image.spatial.to_dict())
        if report:
            st.json(report)
        dest=st.text_input("New unreviewed edit proposal directory")
        if st.button("Save edit proposal"):
            if not dest or not ops:
                raise ValueError("operations and new output required")
            ed.publish(original,sha,ops,dest,max_voxels=limit,max_changed_voxels=budget)
            st.success("Unreviewed proposal saved. Independently inspect all edited anatomy.")
            st.code(digest(Path(dest)/"receipt.json"))
        proposal=st.text_input("Existing proposal directory for separate review")
        receipt=st.text_input("Externally saved proposal receipt SHA256")
        reviewed=st.text_input("New reviewed evidence directory")
        approved=st.checkbox("I separately inspected the complete edited anatomy and explicitly approve this research candidate.")
        if st.button("Publish separately reviewed evidence"):
            if not approved or not all((proposal,receipt,reviewed)):
                raise ValueError("explicit review and pinned proposal required")
            st.json(ed.accept(original,proposal,receipt,reviewed,approved=True))
            st.success("Review chain recorded; no clinical or solver qualification implied.")
    except Exception as exc:
        st.error(f"Editor operation failed: {type(exc).__name__}. Inspect the local inputs.")
