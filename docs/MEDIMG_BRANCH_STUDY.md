# Compare cap spacings on a reviewed branch

The same cap spacing can produce different tetrahedra on different vessel walls. A study keeps the reviewed wall, cut planes, inlet, outlet labels, volume target and repair settings fixed. It changes only the spacing of the interior cap samples. Each candidate gets an independent local EONMesh build and an audit of the resulting Tet4 cells.

## Run the synthetic example

Install EONMedImage with the `geometry` extra and EONMesh with the `vtp` extra in the **same Python environment**. Add `gui` for workbench use. The CI comparison uses EONMesh revision `daab262aae84a7f3e9be9fda4c424514cbd516f7`. For sibling checkouts, run from EONMedImage with fresh output directories.

```sh
python -m pip install ".[geometry,gui]" "../EONMesh[vtp]"
python -m scripts.branch_demo branch-demo
eonmedimage branch-study branch-demo/branches.npz examples/branch_capped.json study --spacings-mm 0.5 0.7 0.8 0.9
eonmedimage branch-study-verify branch-demo/branches.npz study
```

The command accepts the [reviewed capped specification](../examples/branch_capped.json). The explicit list replaces the single `cap_spacing_mm` for this run. Supply two to six distinct, finite, positive values in mm. The local builds run sequentially in separate processes. Each build has a 120-second timeout, adjustable with `--timeout-s` from 1 to 1800. The limit applies to the EONMesh build, excluding reconstruction and audit time.

## Use the workbench

1. Open **Centerline branch editor** and follow the [6 mm oblique vessel tutorial](MEDIMG_CAPPED_BRANCH.md). Enable **Keep exact cut planes**, use **Closed VTP** and review the tags and volume settings.
2. Under **Compare cap spacings**, enter the candidate values separated by commas, review the list and click **Run local mesh study**. A single-spacing export can fail while other spacings remain usable.
3. Compare minimum, fifth percentile (P05) and median Tet4 mean ratio. Choose **Inspect a passing mesh**, then **Inspect low-quality Tet4**. The eight lowest-quality cells are located by their centroids. The selected cell uses its four actual vertices. **Enlarge selected Tet4 in isolation** uses equal axis scales.
4. The distance to a port is the straight-line distance between the cell centroid and the area-weighted port centroid. It does not measure a path along the vessel. LPS locations are in mm and cell volumes are in mm³. Cell IDs are zero-based within that candidate's fluid tetrahedra.
5. **Download mesh study ZIP** includes the report and every passing candidate. Changing settings or withdrawing review invalidates the displayed results. Switching the inspected mesh or cell reuses the completed study.

## Read and verify a result

`study.json` includes the candidate order, failure stage and reason, verified metrics, repair summary and worst cells. `selected_index` is zero-based. `selected_directory` points to the corresponding one-based directory, for example `candidate-03`. Each successful directory contains `branch/` with the reviewed VTP and `mesh/` with the EONMesh output. Failed candidates keep their original position in the report and publish no mesh. If none pass, both selection fields are null, only the input settings and report are retained, and the CLI returns exit code 2.

Only passing meshes are ranked. Higher minimum mean ratio wins, then higher P05, fewer tetrahedra and smaller spacing. This rule compares the supplied candidates. It does not guarantee an engineering acceptance threshold or a converged solution.

To audit just one pair of existing directories, use the candidate named by `selected_directory`. The following example addresses the third candidate.

```sh
eonmedimage branch-mesh-check branch-demo/branches.npz study/candidate-03/branch study/candidate-03/mesh
```

The audit replays the surface from the volume, binds the mesh to the VTP digest and recipe, and runs EONMesh's bundle verification and strict topology analysis. It requires one connected fluid domain, one connected exterior and one connected patch per tag. It checks each port's outward orientation, centroid and plane within 0.00001 mm, and port areas, wall area and enclosed volume within a relative tolerance of 0.000001. Mesh coordinates are converted from metres to LPS millimetres for these comparisons.

`branch-study-verify` uses the same backend and compatible library versions to reproduce the successful surface files, recheck each mesh, recompute its metrics and re-rank the candidates. It checks recorded failures for consistency without retrying them or rerunning TetGen. Hashes detect changes but do not authenticate the report. Keep the volume, geometry, settings, temporary data and derived outputs in controlled storage.

## Example results

On Windows x64 with Python 3.13 and TetGen 0.8.4, both image backends selected **0.8 mm**. All passing meshes enclosed 3,443.5 mm³. The 0.5 mm candidate failed the complete-rim check before meshing. Values below include the requested interior repair.

| Image backend | Spacing (mm) | Tet4 | Minimum mean ratio | P05 | Median |
|---|---:|---:|---:|---:|---:|
| C++ | 0.7 | 16,744 | 0.08915 | 0.43872 | 0.74972 |
| C++ | 0.8 | 16,424 | 0.11107 | 0.43872 | 0.75248 |
| C++ | 0.9 | 16,352 | 0.08599 | 0.43872 | 0.75111 |
| Python | 0.7 | 16,713 | 0.08687 | 0.43872 | 0.75112 |
| Python | 0.8 | 16,430 | 0.10299 | 0.44018 | 0.75154 |
| Python | 0.9 | 16,420 | 0.09276 | 0.43872 | 0.75325 |

In the selected C++ mesh, cell 4247 had the lowest mean ratio. Its centroid was at LPS (17.452, 2.438, 44.099) mm. The nearest port centroid was 6.460 mm away at tag 101. Cell indices and rankings can change across backends and dependency versions. These results are for a manufactured example without a solver run or clinical validation.
