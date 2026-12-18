"""Inspect source and leaf openings, then choose which ones to close."""
from uuid import uuid4

from .vascular.branch_ports import BranchPorts, CUT_AXES, terminals
from .io.branch_exchange import package
from .exchange.branch_bundle import downloads, port_map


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
    # Drop previous downloads unless this rerun reaches the same reviewed export.
    saved = st.session_state.pop("branch_closed_download",None)
    study = st.session_state.pop("branch_mesh_study",None)
    st.caption("Source suggests the inlet. Only terminal targets suggest outlets. Check the geometry "
               "and roles manually. A plane cuts the entire mask. Use an isolated vessel tree.")
    inset = st.number_input("Terminal inset along grid path (mm)",min_value=.1,value=6.,step=.25)
    cycles = st.number_input("Wall smoothing cycles (0 disables)",min_value=0,max_value=10,
                             value=0,step=1,key="branch_smoothing")
    exact = st.checkbox("Keep exact cut planes",key="branch_exact_cuts",
                        help="Keep the requested inset even when a plane passes through a surface "
                             "vertex. Review the resulting rims before export.")
    key = "branch_ports"
    axes = {}
    if st.checkbox("Choose LPS cut axes",key="branch_axes"):
        st.caption("Override individual outward normals only after checking the seed and cut. "
                   "+X is left, +Y is posterior and +Z is superior in LPS.")
        try:
            ports = terminals(editor.report,inset)
        except ValueError as exc:
            st.session_state.pop(key,None)
            st.warning(str(exc))
            return
        for p in ports:
            axis = st.selectbox(f'Outward normal · {p["name"]}',["Path chord",*CUT_AXES],
                                key=f'axis_{editor.revision}_{p["id"]}')
            if axis != "Path chord":
                axes[p["name"]] = axis
    cache = st.session_state.get(key)
    if cache is not None and (cache[0].report is not editor.report or cache[0].inset!=inset
                              or cache[0].smoothing_cycles!=cycles or cache[0].cut_axes!=axes
                              or cache[0].exact_cuts!=exact):
        st.session_state.pop(key)
        cache = None
    if st.button("Build branch surface"):
        st.session_state.pop(key,None)
        try:
            cache = (BranchPorts(editor,inset,smoothing_cycles=cycles,cut_axes=axes,
                                 exact_cuts=exact),uuid4().hex)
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
                   "Outward LPS":", ".join(f"{v:.4f}" for v in p["outward_lps"]),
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
        else:
            st.download_button("Download branch surface ZIP",data,"branch-ports.zip",
                               "application/zip",key="ports_zip_"+review)

    st.subheader("EONMesh geometry")
    mode = st.radio("EONMesh export",["Open wall","Closed VTP"],horizontal=True,
                    key="branch_mesh_type")
    if mode=="Closed VTP":
        st.caption("All ports receive triangulated caps and boundary tags. Preview cap selection "
                   "has no effect. The recipe maps wall ModelFaceID 0 to tag 3. "
                   "VTK is required. The ZIP includes replay.json. After extraction "
                   "run `eonmesh build eonmesh.json -o mesh` and `eonmesh check mesh`.")
    else:
        st.caption("All terminal openings stay open in the exported wall, regardless of preview caps. "
                   "EONMesh closes and tags the openings during meshing. This export is for fluid only.")
        if any(sum(abs(v)>1e-8 for v in p["outward_lps"])>1 for p in branch.ports):
            st.warning("Oblique openings can produce nearly flat tetrahedra during downstream capping. "
                       "Run medical-build and check the mesh. If needed, review an alternative inset "
                       "or choose a suitable LPS cut axis.")
    try:
        rows = port_map(branch, inlet)
    except ValueError as exc:
        st.warning(str(exc))
        return
    id_label,id_field = ("ModelFaceID","branch_id") if mode=="Closed VTP" else ("Opening ID","id")
    st.dataframe([{"Port":labels[r["branch_id"]], id_label:r[id_field],
                   "Role":"Inlet" if r["tag"]==1 else "Outlet", "Boundary tag":r["tag"]}
                  for r in rows],hide_index=True)
    volume = st.number_input("Maximum tetrahedron volume (mm³)",min_value=0.000001,
                             value=1.,step=.1,format="%.6f",key="branch_max_volume")
    identity = f"{token}_{inlet}_{volume}"
    if mode=="Closed VTP":
        _closed_export(st,branch,inlet,volume,identity,saved,study)
        return
    if st.checkbox("I reviewed the open wall, inlet and outlet tags for EONMesh.",
                   key="mesh_review_"+identity):
        try:
            archive,spec = downloads(branch,inlet,volume)
        except (ValueError,RuntimeError,OSError) as exc:
            st.error(f"EONMesh export stopped. {exc}")
            return
        st.download_button("Download EONMesh geometry ZIP",archive,"branch-geometry.zip",
                           "application/zip",key="mesh_zip_"+identity)
        st.download_button("Download branch replay JSON",spec,"branch-replay.json",
                           "application/json",key="mesh_replay_"+identity)


def _closed_export(st,branch,inlet,volume,identity,saved,study):
    spacing = st.number_input("Cap point spacing (mm)",min_value=.001,value=.7,step=.1,
                              format="%.3f",key="branch_cap_spacing")
    repair = st.checkbox("Request interior Tet4 repair in EONMesh",value=True,
                         key="branch_cap_repair",
                         help="EONMesh can relocate interior mesh vertices while keeping the "
                              "reviewed boundary fixed.")
    identity = f"{identity}_{spacing}_{repair}"
    if not st.checkbox("I reviewed all cuts, boundary tags and closed VTP settings for EONMesh.",
                       key="capped_review_"+identity):
        return
    if saved is None or saved["identity"]!=identity:
        try:
            from .exchange.capped_branch import capped_download
            archive,report = capped_download(branch,inlet,volume,spacing,repair)
        except ValueError as exc:
            saved = dict(identity=identity,error=str(exc))
        except (RuntimeError,OSError,ImportError) as exc:
            st.error(f"Closed VTP export stopped. {exc}")
            return
        else:
            saved = dict(identity=identity,archive=archive,report=report)
    st.session_state["branch_closed_download"] = saved
    if "error" in saved:
        st.warning(f'Closed VTP export failed at {spacing:g} mm. {saved["error"]} '
                   'You can still compare other spacings below.')
    else:
        st.caption("Cap triangle quality before volume meshing. Check Tet4 quality in EONMesh.")
        st.dataframe([{"Port":p["name"],"Boundary tag":p["tag"],"Area (mm²)":p["area_mm2"],
                       "Triangles":p["triangles"],"Added points":p["added_points"],
                       "Minimum mean ratio":p["minimum_mean_ratio"]} for p in saved["report"]["ports"]],
                     hide_index=True)
        st.download_button("Download EONMesh closed VTP ZIP",saved["archive"],"branch-closed-vtp.zip",
                           "application/zip",key="capped_zip_"+identity)
    from .branch_study_panel import render_study
    render_study(st,branch,inlet,volume,repair,identity,study)
