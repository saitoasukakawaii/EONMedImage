"""Generate synthetic crossed tubes, reproducible MPR/CPR specs and local archives."""
import argparse
import json
from pathlib import Path

import numpy as np

from eonmedimage import ImageVolume, Spatial, mpr
from eonmedimage.io.volume import write_volume
from eonmedimage.vascular import cpr
from eonmedimage.vascular.cpr_preview import read_cpr


def phantom():
    # Bright and dark tubes cross in projection but are separated by 8 mm at (0, 0).
    spatial = Spatial([-32, -32, -12], [.4, .4, .8])
    x, y, z = np.ogrid[-32:32:161j, -32:32:161j, -12:12:31j]

    def trunk(t):
        return 4*np.sin(t/6) + .23*t, 5*np.cos(t/8) - 1

    cx, cz = trunk(y)
    bright = ((x-cx)**2 + (z-cz)**2)/(2.3 + .035*y)**2
    for start, slope, radius in [(-6, -.95, 1.6), (8, .82, 1.45), (-14, .85, 1.15)]:
        bx, bz = trunk(start)
        t = np.maximum(0, start-y)
        branch = ((x-bx-slope*t)**2 + (z-bz+.18*t)**2)/(radius-.02*t)**2
        bright = np.where(y <= start, np.minimum(bright, branch), bright)
    dark = ((y - 5*np.sin(x/6) + .27*x)**2 + (z + 4*np.cos(x/10))**2)/1.65**2
    texture = np.random.default_rng(7).normal(0, 6, bright.shape)
    background = 25 + 15*np.sin(x/6)*np.cos(y/11) + texture
    signal = background + 345*np.exp(-bright**2) - 320*np.exp(-dark**2)
    image = ImageVolume(np.rint(signal).astype(np.int16), spatial)
    labels = image.with_data(np.where(bright <= 1, 1, np.where(dark <= 1, 2, 0)).astype(np.uint8),
                             "label")
    t = np.linspace(26, -26, 53)
    px, pz = trunk(t)
    return image, labels, np.column_stack([px, t, pz])


def generate(folder):
    folder.mkdir(parents=True, exist_ok=False)
    image, labels, points = phantom()
    write_volume(image, folder/"tubes.npz")
    write_volume(labels, folder/"labels.npz")

    def write(name, body):
        path = folder/(name + ".json")
        path.write_text(json.dumps(body, indent=2, allow_nan=False), encoding="utf-8")
        return path

    common = dict(image="tubes.npz", overlay="labels.npz", reviewed=True)
    axes = dict(coordinate_system="LPS", units="mm")
    slab = dict(slab_thickness_mm=16, slab_step_mm=.4)
    write("paths", dict(**axes, paths=[dict(points=points.tolist())]))
    curve = write("cpr", dict(**common, paths="paths.json", path_index=0, angles_deg=[0, 45, 90],
                              station_step_mm=.4, sample_step_mm=.25, half_width_mm=8,
                              projection="mip", slab_thickness_mm=6, slab_step_mm=.4))
    cpr.reformat_spec(curve, folder/"cpr.npz")
    read_cpr(folder/"cpr.npz")
    for mode in ("single", "mip", "minip", "mean"):
        spec = dict(**common, **axes, center_lps_mm=[0, 0, 0], mode="plane",
                    half_width_mm=30, pixel_step_mm=.25)
        if mode != "single":
            spec.update(projection=mode, **slab)
        out = folder/(mode + ".npz")
        mpr.reformat_spec(write(mode, spec), out)
        with np.load(out, allow_pickle=False) as data:
            info = mpr.pixel_info(data, 0, 120, 120)
            print(mode, json.dumps(info, allow_nan=False))
            if mode in ("mip", "minip"):
                expected = "1" if mode == "mip" else "2"
                if info["label"] != expected or np.sign(info["peak_offset_mm"]) != (1 if mode == "mip" else -1):
                    raise ValueError("unexpected crossing label or signed depth")
    return image


def plot(folder, image):
    """Render the four saved arrays at one window and sample their shared ray."""
    from matplotlib.figure import Figure

    teal, blue, gold = "#5eead4", "#81bfff", "#ffc77b"
    fg, dim, bg = "#edf4fb", "#adbed0", "#0f1a28"
    fig = Figure(figsize=(13.6, 7.6), facecolor=bg)
    fig.text(.044, .928, "Two tubes cross at different depths", fontsize=21, color=fg, weight="bold")
    fig.text(.044, .88, "Synthetic volume    /    60 mm field of view    /    Shared window −320 to 400",
             fontsize=11, color=dim)
    fig.text(.952, .928, "EONMedImage", ha="right", color=teal, fontsize=14, weight="bold")
    panels = [("single", "Single slice", dim), ("mip", "Maximum  ·  MIP", gold),
              ("minip", "Minimum  ·  MinIP", blue), ("mean", "Mean", teal)]
    for i, (name, title, color) in enumerate(panels):
        with np.load(folder/(name + ".npz"), allow_pickle=False) as data:
            info = mpr.pixel_info(data, 0, 120, 120)
            left = .044 + .231*i
            ax = fig.add_axes([left, .425, .215, .385])
            ax.imshow(data["intensity"][0], cmap="gray", vmin=-320, vmax=400, interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(title, loc="left", color=color, fontsize=12, weight="bold", pad=9)
            ax.scatter([120], [120], s=155, facecolors="none", edgecolors=color, linewidths=1.3)
            offset = info.get("peak_offset_mm")
            origin = f"{offset:+.1f} mm" if offset is not None else ("0 mm" if i == 0 else "41 samples")
            fig.text(left, .387, f'{info["intensity"]:.1f}   /   {origin}', fontsize=11, color=color)
            if name == "mip":
                depths = data["depth_offsets_mm"]
                values = mpr.depth_profile(image, data, 0, 120, 120)
    fig.text(.044, .307, "Center pixel intensity", fontsize=13, weight="bold", color=fg)
    fig.text(.952, .307, "16 mm slab    /    0.4 mm step", fontsize=11, color=dim, ha="right")
    ax = fig.add_axes([.09, .10, .853, .177], facecolor=bg)
    ax.axvline(0, color=dim, ls=":", lw=1.)
    ax.plot(depths, values, color=teal, lw=2, marker=".", ms=6)
    for index, color in [(np.argmax(values), gold), (np.argmin(values), blue)]:
        ax.scatter(depths[index], values[index], color=color, s=65, zorder=3)
    ax.set(xlim=(-8, 8), ylim=(-370, 440), yticks=[-300, 0, 300])
    ax.set_xlabel("Signed distance from center plane (mm)", color=dim, labelpad=8)
    ax.tick_params(colors=dim, length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#324050")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(folder/"slab-projections.png", dpi=120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New output directory")
    parser.add_argument("--plot", action="store_true", help="Save comparison PNG with Matplotlib")
    args = parser.parse_args()
    source = generate(args.folder)
    if args.plot:
        plot(args.folder, source)
