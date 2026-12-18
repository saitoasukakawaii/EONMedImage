"""Enhance bright and dark structures in a synthetic anisotropic volume."""
import argparse
import json
from pathlib import Path

import numpy as np

from eonmedimage.io.volume import read_volume, write_volume
from slab_demo import phantom

SIGMAS_MM = [.8, 1.2, 2.]
LOW, HIGH = .08, .3
SEEDS = {"bright": [0, 0, 4], "dark": [0, 0, -4]}


def generate(folder):
    from eonmedimage.vessel_enhancement_io import run_spec

    folder.mkdir(parents=True, exist_ok=False)
    image, labels, _ = phantom()
    write_volume(image, folder/"tubes.npz")
    write_volume(labels, folder/"labels.npz")
    for label_id, (mode, seed) in enumerate(SEEDS.items(), 1):
        # The synthetic reference labels are used only for the comparison below.
        spec = dict(image="tubes.npz", sigmas_mm=SIGMAS_MM, polarity=mode, gamma=40.,
                    low=LOW, high=HIGH, seeds_lps_mm=[seed], reviewed=True,
                    coordinate_system="LPS", units="mm")
        path = folder/(mode + ".json")
        path.write_text(json.dumps(spec, indent=2, allow_nan=False), encoding="utf-8")
        run_spec(path, folder/mode)
        mask = read_volume(folder/mode/"candidate.npz", "mask")
        response = read_volume(folder/mode/"response.npz")
        if any(v.shape != image.shape or not v.spatial.same(image.spatial) for v in (mask, response)):
            raise ValueError("enhancement grid differs from source")
        x, y, _ = np.array(image.shape)//2
        peak = int(np.argmax(response.data[x, y]))
        if not mask.data[x, y, peak] or labels.data[x, y, peak] != label_id:
            raise ValueError(f"{mode} center ray missed the synthetic target")
        target = labels.data == label_id
        count = int(mask.data.sum())
        overlap = int(np.count_nonzero(target & mask.data.astype(bool, copy=False)))
        print(json.dumps(dict(polarity=mode, candidate_voxels=count,
                              center_ray_peak_lps_mm=image.spatial.world([x, y, peak]).tolist(),
                              synthetic_dice=2*overlap/(count + int(target.sum())))))


def plot(folder):
    """Render projections and a depth profile from the saved 3D results."""
    from matplotlib.figure import Figure
    from matplotlib.colors import to_rgb

    image = read_volume(folder/"tubes.npz")
    x, y, _ = np.array(image.shape)//2
    z = image.spatial.origin[2] + np.arange(image.shape[2])*image.spatial.spacing[2]
    fg, muted, bg = "#eff6ff", "#aabbd1", "#0f1a28"
    scale_colors = ["#45dcd2", "#7a96ff", "#ffca69"]
    fig = Figure(figsize=(14, 8), facecolor=bg)
    fig.text(.04, .918, "Bright and dark tubes at a crossing", fontsize=21, weight="bold", color=fg)
    fig.text(.04, .87, "Synthetic volume    /    0.4 × 0.4 × 0.8 mm voxels    /    Projections along LPS z",
             color=muted, fontsize=11)
    fig.text(.958, .918, "EONMedImage", color=scale_colors[0], fontsize=14, weight="bold", ha="right")
    titles = ("Source intensity", "Maximum response", "Seeded mask by filter σ", "Center ray response")
    for col, title in enumerate(titles):
        fig.text(.04 + .226*col, .802, title, fontsize=12, weight="bold", color=fg)

    for row, mode in enumerate(SEEDS):
        response = read_volume(folder/mode/"response.npz").data
        scale = read_volume(folder/mode/"scale_mm.npz").data
        mask = read_volume(folder/mode/"candidate.npz", "mask").data.astype(bool)
        source = (np.max if mode == "bright" else np.min)(image.data, axis=2)
        gray = np.clip((source.astype(float) + 320)/720, 0, 1)
        # Show the winning scale of the strongest retained sample along each ray.
        peak = np.where(mask, response, -1.).argmax(axis=2, keepdims=True)
        chosen = np.take_along_axis(scale, peak, axis=2)[..., 0]
        overlay = np.repeat(.34*gray[..., None], 3, axis=2)
        retained = mask.any(axis=2)
        for sigma, color in zip(SIGMAS_MM, scale_colors):
            overlay[retained & (chosen == np.float32(sigma))] = to_rgb(color)

        bottom = .44 - .386*row
        fig.text(.019, bottom+.175, ["Bright · MIP", "Dark · MinIP"][row], ha="center", va="center",
                 rotation=90, color=fg, fontsize=11, weight="bold")
        for col, array in enumerate((gray, response.max(axis=2), overlay)):
            ax = fig.add_axes([.04 + .226*col, bottom, .20, .35])
            if col == 2:
                ax.imshow(overlay.swapaxes(0, 1), interpolation="nearest")
            else:
                im = ax.imshow(array.T, cmap="gray" if col == 0 else "magma",
                               vmin=0, vmax=1, interpolation="nearest")
            ax.set_axis_off()
            if col == 0:
                ax.scatter(x, y, s=104, facecolors="none", edgecolors=scale_colors[0], lw=1.25)
        ax = fig.add_axes([.742, bottom+.06, .212, .26], facecolor=bg)
        trace = response[x, y]
        ax.plot(z, trace, "-o", color=scale_colors[0], ms=3, lw=1.8)
        ax.axvline(0, color=muted, lw=1, ls=":")
        for level in (LOW, HIGH):
            ax.axhline(level, color=muted, lw=1, ls="--")
        best = trace.argmax()
        ax.scatter(z[best], trace[best], s=52, color=scale_colors[-1], zorder=3)
        ax.set(xlim=(-12, 12), ylim=(-.04, 1.15), xticks=[-12, -6, 0, 6, 12], yticks=[0, .5, 1])
        ax.set_xlabel("LPS z (mm)", color=muted, labelpad=6)
        ax.text(z[best], trace[best]+.1, f"{z[best]:+.1f} mm", color=scale_colors[-1], ha="center")
        ax.tick_params(colors=muted, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#34465a")
    fig.text(.04, .017, "Window   −320 to 400", fontsize=10, color=muted)
    bar = fig.colorbar(im, cax=fig.add_axes([.266, .033, .20, .012]), orientation="horizontal",
                       ticks=[0, .5, 1])
    bar.ax.tick_params(colors=muted, length=0, pad=2, labelsize=9)
    bar.outline.set_visible(False)
    for i, (sigma, color) in enumerate(zip(SIGMAS_MM, scale_colors)):
        fig.text(.492+.071*i, .017, f"● {sigma:.1f} mm", fontsize=10, color=color)
    fig.text(.742, .017, f"Thresholds    {LOW:g} low    /    {HIGH:g} high", fontsize=10, color=muted)
    fig.savefig(folder/"vessel-enhancement.png", dpi=120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New output directory")
    parser.add_argument("--plot", action="store_true", help="Render a comparison PNG with Matplotlib")
    args = parser.parse_args()
    generate(args.folder)
    if args.plot:
        plot(args.folder)
