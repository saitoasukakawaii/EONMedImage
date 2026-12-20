# EONMedImage 0.2.0 — MEDIMG-01–18

Independent, headless medical image processing and patient-specific vascular geometry for research. **Not a clinical diagnostic or treatment-planning device.** No Slicer, MITK, PETSc, GUI or solver dependency in the core. This is the first development baseline; optional backends and actual downstream meshing must pass their own validation gates before release.

## Installation

Python 3.10+; CI targets Python 3.10/3.12 on Linux and Windows, with a full Linux dependency job. Use a fresh virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install '.[all,test]'
python -m pytest -q -rs
eonmedimage --help
```

`pip install .` installs NumPy/SciPy/scikit-image; `.[medical]` adds SimpleITK (ITK/GDCM backend) and pydicom; `.[geometry]` adds VTK. VMTK is an optional externally managed backend: see [backends](docs/backends.md). No automatic algorithm fallback is used for explicit VMTK requests. The package does not choose a license for the owner; review the upstream and project licenses before redistribution.

## 3D vessel enhancement

Use **Vessel enhancement** in the local workbench to highlight bright or dark tubular structures on the original image grid. Compare physical filter scales, refine a candidate mask with thresholds and LPS seeds, then open the result in linked MPR or the label editor. The CLI equivalent is `eonmedimage vessel-enhance spec.json new-output`. [Try the anisotropic crossing example](docs/MEDIMG_IMAGING_12_VESSEL_ENHANCEMENT.md).

## Thick-slab image review

Compare a single slice, maximum intensity (MIP), minimum intensity (MinIP) and mean intensity on the same physical grid. The **Linked MPR viewer** plots the depth profile and can open an extremum in all three single slices. **CPR preview** reports the selected source point along a curved vessel. [Try the synthetic crossing example](docs/MEDIMG_IMAGING_11_SLAB.md).

## End-to-end synthetic workflow

Run from the repository root (requires VTK for clipping):

```bash
eonmedimage phantom output/phantom
eonmedimage inspect output/phantom/image.npz
eonmedimage segment output/phantom/image.npz output/mask.npz --low 200 --high 400
eonmedimage paths output/mask.npz output/paths.json --source 0 0 -10 --target 0 0 10
eonmedimage openings output/mask.npz examples/tube_ports.json
eonmedimage bundle output/mask.npz examples/tube_ports.json output/bundle
eonmedimage check output/bundle
```

The bundle holds `geometry/lumen.obj` (and optional `lumen.vtp`), `anatomy.json`, `spatial.json`, `quality.json`, `provenance.json`, `eonmesh.json` and `manifest.json`. The surface is trimmed with user-specified LPS/mm planes; the user must explicitly identify the inlet and each outlet. Closed surfaces are NOT converted automatically into physiological inlet/outlet models. A CFD recipe is exported by default; optional wall extrusion is a user-specified assumption, not a measured wall. EONMesh performs meshing, SI conversion, detailed manifold/self-intersection checks and interface validation.

In a separate environment containing EONMesh at the validated contract revision (see [exchange](docs/exchange.md)):

```bash
eonmesh inspect output/bundle/geometry/lumen.obj --units mm
eonmesh build output/bundle/eonmesh.json -o output/mesh
eonmesh check output/mesh
```

## Medical formats (local data only)

```bash
eonmedimage dicom-list /controlled-storage/series
eonmedimage dicom-import /controlled-storage/series output/volume.nrrd --series-uid YOUR_LOCAL_SERIES_UID
eonmedimage resample output/volume.nrrd output/resampled.nrrd --spacing 0.5 0.5 0.5
eonmedimage segment output/resampled.nrrd output/mask.nrrd --low 150 --high 600 --seed 10 20 30
```

Thresholds and seeds above are examples, not validated clinical settings. NIfTI, NRRD and MHA use SimpleITK. Classic single-frame CT/MR DICOM series are sorted by physical position and checked for geometry, spacing and scalar intensity consistency. Enhanced/multi-frame, tilted/sheared, irregular stacks and nonlinear modality mappings are rejected. Compressed pixel data depend on installed pydicom decoders. Original DICOM metadata are not carried into derived volumes. This **does not establish anonymization**: voxels, embedded annotations and anatomy may remain identifying. Keep DICOM, derived medical geometry, series UIDs, and logs in controlled storage. Do not upload patient data into GitHub.

## Development scope

See [architecture](docs/architecture.md), [MEDIMG-01–11 evidence](docs/MEDIMG_01_11.md), [exchange contract](docs/exchange.md), and [backend requirements](docs/backends.md). The original baseline excludes the later experimental capabilities described below.

## MEDIMG-12–18 experimental additions

See [validation and remaining gates](docs/MEDIMG_12_18.md). The Slicer bridge is in `extensions/slicer`. Python APIs support explicitly labelled dissection and tears, thickness provenance, PC-MRI phase calibration and flow quadrature, LPS vector flow planes, affine resampling and optional SimpleITK registration, and opt-in local MONAI/nnU-Net inference. No trained clinical model, automated tear identification, measured wall guarantee, conforming patient-specific FSI mesh, or clinical validation is supplied. No automatic patient data upload or weight download.

```bash
eonmedimage dissection-phantom output/dissection
eonmedimage dissection local_label_spec.json output/patient_anatomy
eonmedimage flow-import local_flow_spec.json output/calibrated_flow.npz
eonmedimage flow-plane output/calibrated_flow.npz local_plane_spec.json output/waveform.csv
```

Dissection output is a separate visualization/anatomy bundle, not an EONMesh recipe or conforming FSI mesh. Flow specs are described in the MEDIMG-12–18 document.


## Anatomy closure follow-up

For reviewed combined-lumen segmentation, the dissection specification may provide `combined_lumen` instead of explicit `tears`. Candidate components must bridge both independently labelled lumina and remain outside the flap. A voxel-exact shared-node interface reference and integrity checker are available:

```bash
eonmedimage dissection-check output/dissection
eonmedimage dissection-interfaces output/dissection output/interfaces.npz
```

See [anatomy closure](docs/MEDIMG_ANATOMY_CLOSURE.md) for schema, orientation, validation and limitations. This NPZ is a diagnostic reference, not a solver-ready mesh.

## MEDIMG-19–26: shared material mesh and qualification

See [MEDIMG-19–26](docs/MEDIMG_19_26.md). New bounded reference path: reviewed five-anatomy voxel mask → common-node Tet4 → constrained interface smoothing → EONMesh labelled_tet → explicit synthetic EONSim smoke. The exterior and junctions stay fixed during smoothing; no general self-intersection or production patient mesh guarantee. Public mask validation and anchored PC-MRI phase unwrapping are separate workflows.

## MEDIMG-27–34 research qualification

See [MEDIMG-27–34](docs/MEDIMG_27_34.md): collision-gated common material PLC, jointly smoothed outer wall/flap, constrained TetGen, explicit multi-FL review, real public data comparison and nonzero synthetic FSI. `prepare-fsi` prepares a reviewed research case; it does not claim it has been solved or clinically validated.

## MEDIMG-35–44: local reviewed multiscale workbench

See [MEDIMG-35–44](docs/MEDIMG_35_44.md). Includes full cohort evidence, seed-based anatomy proposals, candidate contact patches, image-constrained wall rays, explicitly calibrated MR DICOM, conservative nodal patch export and SI centerline network with native 0D resistance case generation. Install the optional GUI with `pip install '.[medical,gui]'` and run `eonmedimage gui` locally. The native 1D importer and patient-specific clinical FSI remain unqualified.

## MEDIMG-IMAGING-01: dissection morphometry

Measure explicit true/false lumen and optional flap/thrombus masks on reviewed centerline-normal sections, with physical LPS/mm areas, equivalent diameters and invalid-section flags. Run `eonmedimage section-profile local-spec.json new-profile.json` or select the local workbench workflow. See [section-profile documentation](docs/MEDIMG_IMAGING_01_SECTION_PROFILE.md). Research measurements only; no clinical or solver qualification.

## MEDIMG-IMAGING-02: centerline curved planar reformat

Generate multi-angle intensity and reviewed integer-label CPR with explicit non-affine LPS mapping and validity. Use `eonmedimage cpr cpr-spec.json new-cpr.npz`, or generate and inspect locally with the CPR workbench workflows. See [CPR documentation](docs/MEDIMG_IMAGING_02_CPR.md). Research visualization only; no clinical qualification.

## MEDIMG-IMAGING-03: physical multiplanar reformat

Inspect reviewed scalar images and aligned labels using three linked orthogonal or rotated LPS planes. Run `eonmedimage mpr mpr-spec.json new-mpr.npz`, or select Linked MPR viewer in the local workbench. See [MPR documentation](docs/MEDIMG_IMAGING_03_MPR.md). Research visualization only.

## MEDIMG-IMAGING-04: reviewed tear morphometry

Measure explicitly labelled tear volumes, physical TL/FL contact interfaces, geometric direction and optional reviewed planar polygon area with LPS centerline localization. Run `eonmedimage tear-morphometry local-spec.json new-report.json` or select Reviewed tear morphometry in the local workbench. See [tear morphometry documentation](docs/MEDIMG_IMAGING_04_TEAR.md). Research geometry only; no automatic tear diagnosis or flow interpretation.

## MEDIMG-IMAGING-05: longitudinal dissection morphometry

Subdivide reviewed centerlines with bounded physical spacing, summarize eligible true/false lumen sections without bridging invalid gaps, and optionally screen area reduction relative to explicitly reviewed reference intervals. Run `eonmedimage longitudinal-profile local-spec.json new-profile.json` or select Longitudinal dissection profile in the local workbench. See [longitudinal profile documentation](docs/MEDIMG_IMAGING_05_LONGITUDINAL.md). Research geometry only; no clinical stenosis grading.

## MEDIMG-IMAGING-06: local segmentation editor

Open Local segmentation editor in the workbench for bounded guarded LPS brushes, linked MPR preview, sparse undo/redo, and independently replayable unreviewed proposals. See [label editor documentation](docs/MEDIMG_IMAGING_06_EDITOR.md). The AI evidence-review workflow remains separate. Research use only.

## MEDIMG-IMAGING-07: paired-phase CTA remodeling

Compare reviewed baseline and follow-up native label sections after independently gated rigid LPS alignment, with explicit landmark error and bidirectional common-support checks. Run `eonmedimage phase-remodeling local-spec.json new-report.json` or select Paired-phase CTA remodeling in the workbench. See [paired-phase remodeling documentation](docs/MEDIMG_IMAGING_07_REMODELING.md). Research-only geometric comparison, not clinical qualification.

## MEDIMG-IMAGING-08A: verified scalar volume exchange

Export native intensity, mask and label volumes to NIfTI, NRRD, MHA, VTI and NPZ with exact voxel and physical geometry round-trip gates and replayable hash manifests. Run `eonmedimage volume-exchange spec.json new-directory` or select Verified volume exchange. See [volume exchange documentation](docs/MEDIMG_IMAGING_08A_EXCHANGE.md). For DICOM SEG see below.

## MEDIMG-IMAGING-08B: manual DICOM SEG

Export reviewed native CT/MR labels with per-frame source references and replay verification using [local DICOM SEG exchange](docs/MEDIMG_IMAGING_08B_SEG.md). The SEG may contain identifying information. Keep it in controlled storage.

## MEDIMG-IMAGING-08C: viewer interoperability

[Run the synthetic viewer checks](docs/MEDIMG_IMAGING_08C_VIEWERS.md) to exercise 3D Slicer DICOM SEG, NRRD and NIfTI import and ParaView VTI loading with independently specified voxel and physical-coordinate expectations.

## MEDIMG-IMAGING-09: linked 3D segmentation preview

Install `.[gui,medical]` and enable **Show 3D segmentation** in Linked MPR viewer with a label overlay or in Local segmentation editor. Inspect multiple surfaces, cut through a shared plane, and export a PNG or unreviewed measurement JSON. See [3D preview tutorial and limits](docs/MEDIMG_IMAGING_09_PREVIEW.md).

## MEDIMG-IMAGING-10A: vessel section explorer

In the local workbench choose **Vessel section explorer** to inspect named 3D surfaces, centerline-normal mask sections and linked area and equivalent diameter profiles. [Try the synthetic curved vessel and reversible path adjustments](docs/MEDIMG_IMAGING_10A_EXPLORER.md).

## MEDIMG-IMAGING-10B: verified full-label surface downloads

Use **Export full 3D surfaces** in the vessel section explorer, linked MPR or segmentation editor. Each selected label has its own OBJ, STL or VTP file and a shared LPS/mm manifest. See [surface exchange and replay](docs/MEDIMG_IMAGING_10B_SURFACES.md) for CLI commands, precision and quality limits.

## MEDIMG-IMAGING-10C: pick a 3D brush center

In **Local segmentation editor**, isolate a foreground label, click its visible surface and check the snapped voxel in the linked slices. Apply the existing guarded brush explicitly. See the [local WebGL picker walkthrough](docs/MEDIMG_IMAGING_10C_PICKER.md).

## MEDIMG-IMAGING-10D: centerline branch editor

Pick one source and multiple named targets on an isolated label, preview the paths and download their shared segments in LPS millimetres. See the [synthetic bifurcation tutorial](docs/MEDIMG_IMAGING_10D_BRANCHES.md).

## MEDIMG-IMAGING-10E: continuous 3D brush and eraser

In Local segmentation editor enable surface picking and **Draw continuous stroke**. Drag, inspect the unique voxel count, then apply or redraw. [Continuous stroke tutorial and limits](docs/MEDIMG_IMAGING_10E_STROKES.md).

## MEDIMG-IMAGING-10F: tear contour editor

Draw and confirm a planar outline on a named tear mask, inspect it in 3D and reproduce the measurements from the downloaded specification. See the [two-opening example](docs/MEDIMG_IMAGING_10F_TEAR_EDITOR.md).

## MEDIMG-IMAGING-10G: linked CTA and oblique tear review

Load a same-grid intensity volume alongside the reviewed masks, adjust the drawing plane and inspect two live perpendicular projections. See the [linked views tutorial](docs/MEDIMG_IMAGING_10G_LINKED_TEAR.md).

## MEDIMG-IMAGING-10H: assisted tear outlines

Generate an editable polygon from a reviewed mask and adjust it against local CTA gradients. [Try edge snapping, restoration and explicit confirmation](docs/MEDIMG_IMAGING_10H_ASSIST.md).

## MEDIMG-IMAGING-10I: lumen contour propagation

In **Vessel section explorer**, trace a contiguous segment of one lumen, edit cross-sections and reconstruct an open triangle surface. See the [curved vessel walkthrough](docs/MEDIMG_IMAGING_10I_TRACK.md).

## MEDIMG-IMAGING-10J: open lumen surface checks and exchange

Check an edited section track for folds, self-contact and contact with the original opposite lumen. [Inspect failures or export checked STL and VTP files](docs/MEDIMG_IMAGING_10J_QUALITY.md).

## MEDIMG-IMAGING-10K: paired lumen editing

Edit both lumina on the same path, inspect contact while dragging, and check both applied surfaces after propagation. [Paired editing, area-preserving smoothing and correction rollback](docs/MEDIMG_IMAGING_10K_PAIRED.md).

## MEDIMG-IMAGING-10L: branch surfaces and selectable caps

Reconstruct terminal ports from an isolated label and its seeded tree. Inspect cuts, assign one inlet, choose caps and export labelled VTP. [Bifurcation tutorial and limits](docs/MEDIMG_IMAGING_10L_PORTS.md).

## Reviewed branch geometry for EONMesh

Use **Centerline branch editor → Reconstruct branch ports → EONMesh geometry** to review the opening IDs and boundary tags, download a fluid geometry bundle and replay the cuts locally. The CLI accepts `eonmedimage branch-bundle labels.npz reviewed.json new-bundle`. See the [synthetic Y branch walkthrough](docs/MEDIMG_BRANCH_HANDOFF.md) for explicit cut axes, meshing checks and known limitations of oblique caps.

For oblique ports, select **Keep exact cut planes** and **Closed VTP**. The [pre-capped example](docs/MEDIMG_CAPPED_BRANCH.md) keeps the original 6 mm path-based planes, adds interior cap points and maps the surface IDs to physical boundary tags. Use `eonmedimage branch-capped` to export and `branch-capped-verify` to reproduce the geometry and recipe from the local label volume.

With EONMesh installed, use **Compare cap spacings** or `eonmedimage branch-study` to build and rank up to six Tet4 meshes on the same wall. Inspect the lowest-quality cells in 3D, download all passing meshes and repeat the independent boundary and topology checks. See the [mesh study walkthrough](docs/MEDIMG_BRANCH_STUDY.md).

## Optional C++20 acceleration and SDK

The [architecture review](docs/architecture.md) covers module boundaries, memory use and numerical contracts. The default installation uses the Python reference implementation. Install `./native` alongside the main package and set `EONMEDIMAGE_BACKEND=cpp` before launch to enable the native kernels, including [3D smoothing, region growing, morphology and distance maps](docs/MEDIMG_CPP.md#3d-filters-and-segmentation), [3D affine resampling](docs/MEDIMG_CPP.md#volume-resampling), [multiscale 3D vessel enhancement and seeded masks](docs/MEDIMG_CPP.md#vessel-enhancement) and [thick-slab projections](docs/MEDIMG_CPP.md#planar-and-curved-projections). See [MEDIMG-CPP-01–45 status, build and verification](docs/MEDIMG_CPP.md).

For reviewed skeleton endpoints, multi-target centerlines, physical label sections and contour propagation, see [the vascular walkthrough](docs/MEDIMG_CPP_VASCULAR.md). Rebuild the optional extension for API 7 when upgrading. The standalone C ABI remains at version 1.

Follow the [3D filter and segmentation walkthrough](docs/MEDIMG_IMAGING_13_FILTERS.md) to generate the synthetic input below. Each operation retains the original physical grid.

```sh
eonmedimage gaussian tubes.npz smooth.npz --sigma-mm 0.8
eonmedimage segment smooth.npz grown.npz --low 140 --high 600 --seed 0 0 4
eonmedimage morphology grown.npz closed.npz --operation close --radius-mm 0.8
eonmedimage distance closed.npz signed.npz --mode signed
```

[CPP-17–24 surface and SDK guide](docs/MEDIMG_CPP_SURFACES.md) covers fixed-rim wall smoothing, branch clipping, port closure, direct ITK image access and tagged VTP exchange.

[CPP-25–28 host examples](docs/MEDIMG_CPP_HOSTS.md) reconstruct an oblique image plane with a validity mask and optional 64-bit labels through the installed C ABI, including a .NET 10 consumer and a Python reference comparison.
