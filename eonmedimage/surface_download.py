"""Prepare a session-local download only on an explicit request."""
from .io.surface_exchange import FORMATS, build, section_source


def render(st, source, selected, prefix, *, section=False):
    with st.expander("Export full 3D surfaces"):
        st.caption("Exports the complete selected labels in LPS millimetres. Display cuts, opacity "
                   "and centerline shifts are ignored. Keep this unreviewed geometry local.")
        formats = st.multiselect("Mesh formats", list(FORMATS), default=["obj","stl"],
                                 key=prefix+"_formats")
        if not st.button("Prepare surface ZIP", key=prefix+"_prepare",
                         disabled=not formats or not selected):
            return
        try:
            if section:
                volume, anatomy = section_source(source)
                labels = [i for i,name in anatomy.items() if name in selected and source[name].data.any()]
                skipped = [name for name in selected if not source[name].data.any()]
                if skipped:
                    st.warning("Empty masks omitted: " + ", ".join(skipped))
                if not labels:
                    return
            else:
                volume, anatomy, labels = source, None, selected
            data, report = build(volume,labels,formats,anatomy=anatomy)
        except (ValueError, RuntimeError, ImportError, OSError) as exc:
            st.error(f"Surface export stopped. {exc}")
            return
        if any(row["touches_border"] for row in report["layers"]):
            st.warning("Some labels touch the image boundary. Their surfaces include artificial closure.")
        st.caption("Exported IDs in order: " + ", ".join(r["label"] for r in report["layers"]))
        st.download_button("Download surface ZIP",data,"surfaces.zip","application/zip",
                           key=prefix+"_zip")
