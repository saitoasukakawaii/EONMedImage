"""Local-only CPR preview UI; no upload, no diagnostic interpretation."""
from zipfile import BadZipFile

import numpy as np

from .vascular.cpr_preview import read_cpr, preview_rgb, pixel_info


def render(st):
    st.subheader('Curved planar reformat preview')
    st.caption('Local generated CPR NPZ only. Vertical position is station index, not a uniform physical distance. Use the pixel inspector for LPS millimetres.')
    source=st.text_input('Local CPR NPZ path',key='cpr_source')
    reviewed=st.checkbox('I reviewed the local file and have permission to inspect it.',key='cpr_reviewed')
    if not source or not reviewed:
        return
    try:
        meta,data=read_cpr(source)
    except (ValueError, OSError, TypeError, KeyError, RuntimeError, BadZipFile) as exc:
        st.error(f'Invalid CPR archive: {type(exc).__name__}.')
        return
    views,rows,cols=meta['shape']
    view=st.selectbox('Reformat angle',list(range(views)),format_func=lambda i:f"{data['angles_deg'][i]:g}°")
    valid=data['valid'][view]
    if 'projection' in data:
        depths = data['depth_offsets_mm']
        mode = data['projection'].item()
        title = {'mip':'Maximum intensity (MIP)', 'minip':'Minimum intensity (MinIP)',
                 'mean':'Mean intensity'}[mode]
        partial = np.count_nonzero(valid & (data['valid_count'][view] < len(depths)))
        st.caption(f"{title} · {depths[-1]-depths[0]:g} mm slab · {len(depths)} samples "
                   f"at {depths[1]-depths[0]:g} mm spacing · {partial} partially covered pixels.")
        if mode == 'mean':
            st.caption('The mean uses only in-volume samples. The inspector reports the center of '
                       'the slab. Labels are available only where the center is inside the volume.')
        else:
            st.caption('The inspector shows the slab center in lps_mm and the selected sample in '
                       'peak_lps_mm. Labels follow the selected sample.')
    if not valid.any():
        st.warning('No valid intensity samples in this view.')
        low,high=-1.,1.
    else:
        low,high=(float(x) for x in np.percentile(data['intensity'][view][valid],[2,98]))
        if low>=high:
            low,high=low-.5,high+.5
    low=st.number_input('Window minimum',value=low,key='cpr_low')
    high=st.number_input('Window maximum',value=high,key='cpr_high')
    selected=None
    if 'overlay' in data:
        raw=st.text_input('Highlight exact positive label ID (optional)',key='cpr_label')
        if raw.strip():
            try:
                selected=int(raw)
                if not 0<selected<2**64:
                    raise ValueError('label outside supported range')
            except ValueError:
                st.error('Enter a positive integer label ID.')
                return
    try:
        rgb=preview_rgb(data,int(view),float(low),float(high),label_id=selected)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.image(rgb,caption='Magenta: outside image support. Cyan: selected label. Grey: intensity.')
    st.caption(f"{int(valid.sum())}/{valid.size} valid pixels · {data['arc_length_mm'][-1]:.3f} mm path length.")
    station=st.slider('Station index',0,rows-1,0,key='cpr_station')
    offset=st.slider('Offset index',0,cols-1,cols//2,key='cpr_offset')
    st.json(pixel_info(data,int(view),int(station),int(offset)))
