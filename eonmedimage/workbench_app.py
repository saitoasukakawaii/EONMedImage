"""Local research workbench. No file upload, cloud service, or inferred clinical inputs."""
import streamlit as st
from eonmedimage.workbench import ACTIONS,execute

st.set_page_config(page_title='EONMedImage research workbench',layout='wide')
st.title('EONMedImage | Research workbench')
st.caption('Local paths only. No automatic upload. Review anatomy, calibration, mesh and physical inputs before execution.')
st.warning('Research software, not a clinical diagnostic or treatment-planning device. Keep medical files in controlled storage.')
action=st.selectbox('Workflow',[*ACTIONS,'AI orthogonal slice editor','CPR preview','Linked MPR viewer','Vessel enhancement','Local segmentation editor','Vessel section explorer','Centerline branch editor','Tear contour editor'])
if action=='Vessel enhancement':
    from eonmedimage.vessel_enhancement_panel import render
    render(st)
    st.stop()
if action=='Tear contour editor':
    from eonmedimage.tear_panel import render
    render(st)
    st.stop()
if action=='Centerline branch editor':
    from eonmedimage.path_panel import render
    render(st)
    st.stop()
if action=='Vessel section explorer':
    from eonmedimage.section_panel import render
    render(st)
    st.stop()
if action=='Local segmentation editor':
    from eonmedimage.label_editor_panel import render
    render(st)
    st.stop()
if action=='Linked MPR viewer':
    from eonmedimage.mpr_panel import render
    render(st)
    st.stop()
if action=='CPR preview':
    from eonmedimage.cpr_panel import render
    render(st)
    st.stop()
if action=='AI orthogonal slice editor':
    from eonmedimage.ai_editor_panel import render
    render(st)
    st.stop()
st.write('Select reviewed local inputs and a new output location. See MEDIMG-35–44 documentation for each specification.')
with st.form('workflow'):
    paths=[st.text_input(label,key=action+str(i)) for i,label in enumerate(ACTIONS[action][1])]
    reviewed=st.checkbox('I reviewed these inputs, permissions, anatomical assumptions and output location.')
    timeout=int(st.number_input('Local execution limit (seconds)',min_value=30,max_value=3600,value=1800))
    run=st.form_submit_button('Run selected local workflow')
if run:
    if not reviewed: st.error('Explicit review is required.')
    else:
        try:
            with st.spinner('Executing locally'):
                code,stdout,stderr=execute(action,paths,timeout)
            if code: st.error(f'Workflow returned {code}. Inspect local output; no acceptance claimed.')
            else: st.success('Local command completed. Review numerical and qualification reports before using results.')
            if stdout: st.code(stdout[-20000:])
            if stderr: st.code(stderr[-20000:])
        except Exception as exc:
            st.error(f'Local workflow failed: {type(exc).__name__}. Check inputs and dependencies.')
