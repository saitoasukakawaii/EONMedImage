"""Inspect source and leaf openings, then choose which ones to close."""
from uuid import uuid4

from .vascular.branch_ports import BranchPorts
from .io.branch_exchange import package


def scene(branch,selected,inlet):
    import plotly.graph_objects as go
    fig = go.Figure()
    p = branch.wall.points
    def layer(f,color,name,opacity):
        fig.add_mesh3d(x=p[:,0],y=p[:,1],z=p[:,2],i=f[:,0],j=f[:,1],k=f[:,2],
                       color=color,opacity=opacity,hoverinfo="name",name=name)
    layer(branch.wall.faces,"#36b5ab","Vessel wall",.45)
    for port in branch.ports:
        i = port["id"]
        title = f'{i} · {port["name"]}'
        color = "#f66171" if i==inlet else "#747bff"
        if i in selected:
            layer(branch.caps[i],color,title,1.)
        loop = port["loop"]
        x,y,z = p[loop+[loop[0]]].T
        fig.add_scatter3d(x=x,y=y,z=z,mode="lines",name=title,line=dict(color=color,width=6))
    fig.update_layout(scene=dict(aspectmode="data",xaxis_title="L (mm)",yaxis_title="P (mm)",
                                 zaxis_title="S (mm)"),height=480,margin=dict(l=0,r=0,b=0,t=0),
                      uirevision="branch-ports",legend=dict(orientation="h"))
    return fig


def render(st,editor):
    st.caption("Source suggests the inlet. Only terminal targets suggest outlets. Check the geometry "
               "and roles manually. A plane cuts the entire mask. Use an isolated vessel tree.")
    inset = st.number_input("Terminal inset along grid path (mm)",min_value=.1,value=6.,step=.5)
    cycles = st.number_input("Wall smoothing cycles (0 disables)",min_value=0,max_value=10,
                             value=0,step=1,key="branch_smoothing")
    key = "branch_ports"
    cache = st.session_state.get(key)
    if cache is not None and (cache[0].report is not editor.report or cache[0].inset!=inset
                              or cache[0].smoothing_cycles!=cycles):
        st.session_state.pop(key)
        cache = None
    if st.button("Build branch surface"):
        st.session_state.pop(key,None)
        try:
            cache = (BranchPorts(editor,inset,smoothing_cycles=cycles),uuid4().hex)
        except ImportError:
            st.error("Install eonmedimage[geometry] for port reconstruction.")
            return
        except (ValueError,RuntimeError) as exc:
            st.error(f"Reconstruction stopped. {exc}")
            return
        st.session_state[key] = cache
    if cache is None:
        return
    branch,token = cache
    if cycles:
        st.caption(f"Fixed port rims · closed volume change {branch.volume_change:+.2%}. "
                   "Inspect narrow branches and possible surface intersections before export.")
    labels = {p["id"]:f'{p["id"]} · {p["name"]}' for p in branch.ports}
    inlet = st.selectbox("Inlet port",list(labels),format_func=labels.get,key="in_"+token)
    selected = st.multiselect("Close selected ports",list(labels),format_func=labels.get,
                              default=list(labels),key="caps_"+token)
    st.plotly_chart(scene(branch,selected,inlet),key="branch_ports_plot")
    st.dataframe([{"Port":labels[p["id"]],"Role":"Inlet" if p["id"]==inlet else "Outlet",
                   "State":"Capped" if p["id"] in selected else "Open",
                   "Area (mm²)":p["area_mm2"],"Perimeter (mm)":p["perimeter_mm"]}
                  for p in branch.ports],hide_index=True)
    mesh,_ = branch.surface(selected)
    q = mesh.quality()
    st.write(f'{len(labels)-len(selected)} open ports · {q["triangles"]} triangles · '
             f'{q["nonmanifold_edges"]} nonmanifold edges')
    review = token+str((inlet,sorted(selected)))
    if st.checkbox("I reviewed the terminal cuts, roles and closures.",key="review_"+review):
        try:
            data = package(branch,selected,inlet)
        except (RuntimeError,ValueError,ImportError) as exc:
            st.error(f"VTP export stopped. {exc}")
            return
        st.download_button("Download branch surface ZIP",data,"branch-ports.zip",
                           "application/zip",key="ports_zip_"+review)
