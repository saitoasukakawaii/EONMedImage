"""Session-local EONMesh comparison and inspection of low-quality cells."""
import math
from uuid import uuid4

from .branch_panel import scene


def parse_spacings(raw):
    fields = raw.split(",")
    if not 2 <= len(fields) <= 6:
        raise ValueError("Enter two to six comma-separated cap spacings.")
    try:
        values = [float(field) for field in fields]
    except ValueError as exc:
        raise ValueError("Use numbers in millimetres separated by commas.") from exc
    if len(set(values)) != len(values) or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Choose distinct, finite, positive cap spacings.")
    return values


def cell_scene(branch, inlet, audit, focus, *, detail=False):
    import plotly.graph_objects as go

    cells = audit["worst_cells"]
    cell = cells[focus]
    center = cell["centroid_lps_mm"]
    vertices = cell["vertices_lps_mm"]
    if detail:
        # Equal axis scales preserve thin or flattened cells when viewed in isolation.
        span = 1.25*max(abs(p[k]-center[k]) for p in vertices for k in range(3))
        axes = {axis: dict(title=f"{label} (mm)", range=[c-span, c+span], nticks=4)
                for axis, label, c in zip(("xaxis", "yaxis", "zaxis"), "LPS", center)}
        fig = go.Figure()
        fig.update_layout(scene=dict(aspectmode="cube", **axes), height=480, showlegend=False,
                          margin=dict(l=0,r=0,b=0,t=0))
        cells, focus = [cell], 0
    else:
        fig = scene(branch, [], inlet)
        fig.data[0].opacity = .22
        port = next(p for p in audit["ports"] if p["tag"] == cell["nearest_port_tag"])
        x, y, z = zip(center, port["centroid_lps_mm"])
        fig.add_scatter3d(x=x, y=y, z=z, mode="lines", name="Nearest port centroid",
                          line=dict(color="#da890e", width=4, dash="dash"), hoverinfo="skip")
    # The audit returns positive Tet4 connectivity in LPS order.
    x, y, z = zip(*vertices)
    fig.add_mesh3d(x=x, y=y, z=z, i=[1,0,0,0], j=[2,3,1,2], k=[3,2,3,1],
                   flatshading=True, color="#ffab16", opacity=.65, hoverinfo="skip",
                   name="Selected Tet4")
    x, y, z = zip(*(vertices[i] for i in (0,1,2,0,3,1,2,3)))
    fig.add_scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color="#622600", width=4),
                      showlegend=False, hoverinfo="skip")
    x, y, z = zip(*(c["centroid_lps_mm"] for c in cells))
    fig.add_scatter3d(
        x=x, y=y, z=z, mode="markers", name="Tet4 centroids",
        marker=dict(size=[10 if i == focus else 5 for i in range(len(cells))],
                    color=["#ffab16" if i == focus else "#7538af" for i in range(len(cells))],
                    line=dict(color="#251739", width=1)),
        text=[f'Cell {c["cell_index"]} · mean ratio {c["mean_ratio"]:.6g}' for c in cells],
        hovertemplate="%{text}<br>L %{x:.3f} · P %{y:.3f} · S %{z:.3f} mm<extra></extra>")
    return fig


def _review(st, branch, inlet, report, token):
    candidates = report["candidates"]
    best = report["selected_index"]
    passed = {}
    rows = []
    for i, case in enumerate(candidates):
        row = {"Spacing (mm)": case["cap_spacing_mm"]}
        if case["status"] == "passed":
            passed[i] = case
            audit = case["audit"]
            q = audit["mean_ratio"]
            row.update({"Result": "Selected" if i == best else "Passed", "Tet4": audit["tetrahedra"],
                        "Minimum": q["min"], "P05": q["p05"], "Median": q["median"],
                        "Volume (mm³)": audit["volume_mm3"], "Directory": case["directory"]})
        else:
            row.update({"Result": "Failed", "Reason": case["reason"]})
        rows.append(row)
    st.dataframe(rows, hide_index=True)
    if best is None:
        st.warning("No mesh passed the checks. The ZIP contains the report and settings only.")
        return
    st.success(f'Selected {passed[best]["cap_spacing_mm"]:g} mm · '
               f'minimum mean ratio {passed[best]["audit"]["mean_ratio"]["min"]:.6g}')
    st.caption("Higher minimum Tet4 mean ratio ranks first. Ties favour higher P05, fewer cells, "
               "then smaller spacing. Inspect the mesh before use.")
    keys = list(passed)
    def name(i):
        return f'{passed[i]["cap_spacing_mm"]:g} mm · {passed[i]["directory"]}'
    idx = st.selectbox("Inspect a passing mesh", keys, index=keys.index(best),
                       format_func=name, key=f"study_mesh_{token}")
    audit = passed[idx]["audit"]
    cells = audit["worst_cells"]
    def label(i):
        return f'Cell {cells[i]["cell_index"]} · mean ratio {cells[i]["mean_ratio"]:.6g}'
    focus = st.selectbox("Inspect low-quality Tet4", list(range(len(cells))),
                         format_func=label, key=f"study_cell_{token}_{idx}")
    cell = cells[focus]
    coords = ", ".join(f"{v:.3f}" for v in cell["centroid_lps_mm"])
    st.caption(f'Volume {cell["vol_mm3"]:.6g} mm³ · gold marker at LPS ({coords}) mm. '
               f'Nearest port centroid · {cell["nearest_port"]} (tag {cell["nearest_port_tag"]}), '
               f'{cell["distance_to_port_mm"]:.3f} mm straight-line distance.')
    detail = st.checkbox("Enlarge selected Tet4 in isolation", key=f"study_detail_{token}")
    st.plotly_chart(cell_scene(branch, inlet, audit, focus, detail=detail), key=f"study_scene_{token}")


def render_study(st, branch, inlet, volume, repair, export_id, previous):
    st.markdown("#### Compare cap spacings")
    st.caption("Build and check 2–6 local meshes with EONMesh[vtp]. Only cap spacing varies. "
               "The study keeps the reviewed wall, roles, volume target and repair settings.")
    raw = st.text_input("Candidate cap spacings (mm)", value="0.7, 0.8, 0.9",
                        max_chars=128, key="branch_study_spacings")
    try:
        spacings = parse_spacings(raw)
    except ValueError as exc:
        st.warning(str(exc))
        return
    identity = f"{export_id}_{spacings}"
    confirmed = st.checkbox("I reviewed the candidate spacings and approve local mesh generation.",
                            key="branch_study_review_"+identity)
    run = st.button("Run local mesh study", disabled=not confirmed, key="branch_study_run")
    if not confirmed:
        return
    if run:
        try:
            from .exchange.branch_study import study_download
            with st.spinner(f"Building and checking {len(spacings)} local meshes"):
                archive, report = study_download(branch, inlet, volume, spacings, repair)
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            st.error(f"Mesh study stopped. {exc}")
            return
        previous = (identity, uuid4().hex, archive, report)
    if previous is None or previous[0] != identity:
        return
    st.session_state["branch_mesh_study"] = previous
    _, token, archive, report = previous
    _review(st, branch, inlet, report, token)
    st.download_button("Download mesh study ZIP", archive, "branch-study.zip",
                       "application/zip", key=f"study_download_{token}")
