# Local manual DICOM SEG exchange

Install with `pip install '.[medical]'`. Keep the source series, specification, logs and SEG in controlled storage. The writer copies patient and study attributes and references original instances. This output is **not anonymized**. Use synthetic inputs for tests and never commit patient files.

1. Use `eonmedimage dicom-list src` locally and select the original classic single-frame CT or MR series. Check provenance manually. Another scan can share the same geometry.
2. Supply a manually drawn and reviewed integer label volume on that exact grid, with background 0. Resampling, cropped grids, AI proposals and overlapping masks are unsupported. Paths are relative to the JSON. Replace the example UID and local test codes with reviewed values. Codes are [value, scheme, meaning]. Use short ASCII labels.
3. Save the following as `spec.json` and run the two commands below, or use Export and Verify manual DICOM SEG in the workbench.

```json
{
  "source": "src",
  "series_uid": "1.2.3.4.5",
  "labels": "labels.nrrd",
  "reviewed_manual": true,
  "segments": [
    {"value": 7, "label": "Region A", "category": ["1","99TEST","Category"], "type": ["2","99TEST","Region"]}
  ]
}
```

```sh
eonmedimage dicom-seg spec.json new-seg.dcm
eonmedimage dicom-seg-verify spec.json new-seg.dcm
```

The array order in segments defines SEG numbers starting at 1. Each positive label must appear exactly once in the mapping. Up to 64 segments and 256 million voxel-segment pairs are accepted. Allow memory for decoded source volumes and frames. All slices including empty frames are retained. The output parent must exist and support hard links. Existing files are never overwritten.

Verification reads the local source and labels again, checks coded descriptions, series inventory, frame geometry and source references, then compares decoded pixels by segment and instance UID regardless of frame order. This checks this writer's dense binary profile only. It does not certify arbitrary DICOM objects, terminology, viewer interoperability, label provenance or clinical use.
