"""Session-local review of native-grid vessel responses and candidate masks."""
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .core.image import fingerprint
from .io.volume import read_volume
from .label_editor import MAX_VOXELS
from .vessel_enhancement import candidate_mask, enhance
from .vessel_enhancement_io import save_result


_SESSION = "ve_session"
_CANDIDATE = "ve_candidate"
_FILE_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError,
                EOFError, BadZipFile)


def _clear(st):
    st.session_state.pop(_SESSION, None)
    st.session_state.pop(_CANDIDATE, None)


def _files(source, roi):
    stamps = []
    for path in ([source, roi] if roi else [source]):
        stat = Path(path).stat()
        stamps.append((stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return tuple(stamps)


def _preview(image, result, candidate, axis, point, low, high):
    """Sample the four aligned slices on one bounded, square-pixel display grid."""
    if not low < high or not np.isfinite(high-low):
        raise ValueError("Enter increasing window bounds.")
    u, v = [i for i in range(3) if i != axis]
    lengths = np.asarray(image.shape)[[u, v]] * image.spatial.spacing[[u, v]]
    width, height = np.maximum(1, np.rint(lengths / lengths.max() * 360).astype(int))
    col = np.floor((np.arange(width)+.5) * image.shape[u]/width).astype(int)
    row = np.floor((np.arange(height)+.5) * image.shape[v]/height).astype(int)
    xyz = [None]*3
    xyz[u], xyz[v], xyz[axis] = col[None, :], row[:, None], point[axis]
    x = int((point[u]+.5)*width/image.shape[u])
    y = int((point[v]+.5)*height/image.shape[v])

    def plane(volume):
        pixels = volume.data[tuple(xyz)]
        # A large source can have multiple voxels per display pixel. Match
        # the exact inspected voxel at the crosshair on all four panels.
        pixels[y, x] = volume.data[point]
        return pixels

    gray = np.clip(plane(image).astype(float), low, high)
    gray = np.rint(255*((gray-low)/(high-low))).astype(np.uint8)
    response = np.rint(255*plane(result.response)).astype(np.uint8)
    sigma = np.rint(255*(plane(result.scale_mm)/max(result.sigmas_mm))).astype(np.uint8)
    overlay = np.repeat(gray[..., None], 3, axis=2)
    selected = plane(candidate).astype(bool)
    overlay[selected] = .45*overlay[selected] + .55*np.array([0, 230, 255])
    dy, dx = np.ogrid[:height, :width]
    distance = np.maximum(abs(dx-x), abs(dy-y))
    cross = ((dx == x) | (dy == y)) & (distance >= 4) & (distance <= 12)
    panels = [np.repeat(a[..., None], 3, axis=2) for a in (gray, response, sigma)] + [overlay]
    for panel in panels:
        panel[cross] = (255, 230, 0)
    return panels


def _set_seed(st, point):
    st.session_state["ve_seeds"] = " ".join(map(str, point))


def _inspect(st, image, result, candidate):
    axis = "XYZ".index(st.radio("Slice normal in source grid", ["X", "Y", "Z"], index=2,
                                horizontal=True, key="ve_axis"))
    size = image.shape[axis]
    index = st.slider("Slice index", 0, size-1, size//2, key=f"ve_slice_{axis}")
    u, v = [i for i in range(3) if i != axis]
    direction = image.spatial.direction
    st.caption(f"Right LPS {direction[:,u].round(3).tolist()} · down LPS {direction[:,v].round(3).tolist()}"
               " · nearest-voxel display with physical aspect ratio. Yellow marks the inspected voxel.")
    left, right = st.columns(2)
    low = left.number_input("Window minimum", key="ve_window_min")
    high = right.number_input("Window maximum", key="ve_window_max")
    left, right = st.columns(2)
    xyz = [0]*3
    xyz[axis] = index
    for col, dim in ((left, u), (right, v)):
        xyz[dim] = col.number_input(f"Inspect {'XYZ'[dim]} index", 0, image.shape[dim]-1,
                                    image.shape[dim]//2, key=f"ve_index_{dim}")
    at = tuple(xyz)
    try:
        images = _preview(image, result, candidate, axis, at, low, high)
    except ValueError as exc:
        st.error(str(exc))
        return
    captions = ("Source", "Response · 0–1", f"Best σ · 0–{max(result.sigmas_mm):g} mm",
                "Candidate · cyan")
    for col, rgb, caption in zip(st.columns(4), images, captions):
        col.image(rgb, caption=caption)
    point = image.spatial.world(xyz).tolist()
    st.json(dict(index_xyz=xyz, lps_mm=point,
                 intensity=float(image.data[at]), response=float(result.response.data[at]),
                 sigma_mm=float(result.scale_mm.data[at]), candidate=bool(candidate.data[at])))
    st.button("Use inspected voxel as the only seed", key="ve_set_seed",
              disabled=not bool(candidate.data[at]), on_click=_set_seed, args=(st, point))


def render(st):
    st.subheader("Vessel enhancement")
    st.caption("Compare tube-like features at several physical scales. Scale describes the filter "
               "width. Candidate masks require independent review.")
    source = st.text_input("Local intensity volume", key="ve_source").strip()
    roi = st.text_input("Aligned binary ROI volume (optional)", key="ve_roi").strip()
    if not st.checkbox("I reviewed the local inputs and have permission to process them.",
                       key="ve_review"):
        _clear(st)
        return
    polarity = st.radio("Tube contrast", ["bright", "dark"], horizontal=True, key="ve_polarity")
    left, right = st.columns(2)
    scales = left.text_input("Scales σ in mm (space-separated)", "0.8 1.2 2.0", key="ve_scales")
    gamma = right.number_input("Gamma in source intensity units", value=40., key="ve_gamma")
    identity = (source, roi, polarity, scales, gamma)
    if st.button("Enhance vessels", key="ve_run", disabled=not source):
        _clear(st)
        try:
            stamps = _files(source, roi)
            image = read_volume(source)
            mask = read_volume(roi, "mask") if roi else None
        except _FILE_ERRORS as exc:
            st.error(f"Check the local intensity volume and optional binary ROI ({type(exc).__name__}).")
            return
        try:
            sigmas = [float(s) for s in scales.split()]
            with st.spinner("Computing 3D vessel response"):
                result = enhance(image, sigmas_mm=sigmas, polarity=polarity, gamma=gamma, roi=mask)
        except (ValueError, OverflowError) as exc:
            st.error(f"Cannot enhance the volume. {exc}")
            return
        st.session_state[_SESSION] = (identity, stamps, image, result)
        minimum, maximum = float(image.data.min()), float(image.data.max())
        st.session_state["ve_window_min"] = minimum
        st.session_state["ve_window_max"] = maximum if maximum > minimum else minimum+1.
        for widget in ("ve_seeds", "ve_output"):
            st.session_state.pop(widget, None)

    session = st.session_state.get(_SESSION)
    if session is None:
        return
    original, stamps, image, result = session
    try:
        current = original == identity and _files(source, roi) == stamps
    except (OSError, ValueError):
        current = False
    if not current:
        _clear(st)
        st.warning("Inputs or filter settings changed. Run enhancement again.")
        return
    st.caption(f"Loaded snapshot · XYZ {list(image.shape)} · spacing "
               f"{image.spatial.spacing.round(4).tolist()} mm. Adjust thresholds without refiltering.")
    left, right = st.columns(2)
    low = left.number_input("Minimum connected response", value=.08, step=.01, key="ve_low")
    high = right.number_input("Strong response threshold", value=.30, step=.01, key="ve_high")
    seeds = st.text_area("Keep components containing LPS seeds (optional, one x y z per line in mm)",
                         key="ve_seeds")
    params = (low, high, seeds)
    cached = st.session_state.get(_CANDIDATE)
    try:
        points = [[float(x) for x in line.split()] for line in seeds.splitlines() if line.strip()]
        options = dict(low=low, high=high, seeds_lps_mm=points or None)
        if cached is None or cached[0] != params:
            candidate = candidate_mask(result, **options)
            cached = (params, candidate, int(np.count_nonzero(candidate.data)))
            st.session_state[_CANDIDATE] = cached
    except (ValueError, OverflowError) as exc:
        st.error(f"Check the thresholds and LPS seeds. {exc}")
        return
    _, candidate, count = cached
    st.write(f"Candidate · {count:,} voxels · {count*np.prod(image.spatial.spacing):,.3f} mm³")
    if not count:
        st.warning("No voxels survived. Review the response and thresholds before saving an empty mask.")
    _inspect(st, image, result, candidate)
    formats = {"NPZ only": None, "NPZ + NIfTI": "nifti", "NPZ + NRRD": "nrrd", "NPZ + MHA": "mha"}
    export = st.selectbox("Export format", list(formats), key="ve_format",
                          help="Additional medical formats require eonmedimage[medical].")
    output = st.text_input("New local output directory", key="ve_output",
                           help="Choose a new directory under an existing parent.").strip()
    if st.button("Save candidate and maps", key="ve_save", disabled=not output):
        try:
            if Path(output).exists() or Path(output).is_symlink():
                st.error("The output already exists. Choose a new directory.")
                return
            if (fingerprint(read_volume(source)) != result.source_sha256
                    or (roi and fingerprint(read_volume(roi, "mask")) != result.roi_sha256)):
                _clear(st)
                st.error("Input data changed. Run enhancement again before saving.")
                return
            save_result(output, result, **options, extra_format=formats[export])
        except RuntimeError:
            st.error("Cannot write the selected format. Check SimpleITK support and local permissions.")
            return
        except _FILE_ERRORS as exc:
            st.error(f"Cannot save to that location ({type(exc).__name__}). Check the directory and permissions.")
            return
        st.success(f"Saved candidate, response and scale maps ({export}) with report.json. "
                   "Open candidate.npz as label 1 in Linked MPR viewer.")
        st.caption(f"Local segmentation editor accepts grids up to {MAX_VOXELS:,} voxels.")
