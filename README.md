# Structural descriptors and Voronoi analysis of disordered Fe₂MB borides

Companion code for *Computational Screening and Thermoelectric Transport in Disordered Fe₂MB Borides*.

This release covers the structural analyses in Figure 3 and Supplementary Tables S7–S11. It contains the scripts, reference structures and selected data needed to check the 128-descriptor screen. The separate complete-cell surface analysis also requires the inputs in Supplementary Data 8.

## Contents

| Directory | Contents and purpose |
| --- | --- |
| `descriptors_statistics/structures/` | Ten 128-atom structures in VASP format, one per composition. |
| `descriptors_statistics/data/` | Supplementary Data 4, the descriptor catalogue and the F118 sensitivity reference table. |
| `descriptors_statistics/scripts/` | Descriptor extraction, statistical tests and face-count sensitivity checks. |
| `voronoi_surface/scripts/` | Extraction of complete periodic Voronoi cells and their face areas. |
| `voronoi_surface/` | Surface-area statistics, regression and cross-validation, with the environment records from Supplementary Data 8. |

**Structure scope.** All ten `.vasp` files, including `ScVMnFeB.vasp`, are supplied solely for descriptor calculations and Voronoi structural analysis. Validation of these files is limited to those uses. Each structure has 64 Fe, 32 B and 32 M atoms. The Voronoi tessellation uses only the 32 M atoms.

## Environment

Run the commands below from the repository root in an isolated Python environment. The descriptor scripts use NumPy and SciPy. The surface analysis also uses pandas. The verification runs used Python 3.14.0 with the following package versions.

```sh
python -m pip install numpy==2.3.3 scipy==1.16.2 pandas==3.0.2
```

The files `voronoi_surface/environment_versions.json` and `voronoi_surface/requirements.txt` record the original Supplementary Data 8 environment, including its plotting dependencies. Keep that environment separate if using those pins.

## 1. Descriptors, statistics and sensitivity

The following commands check the existing inputs without writing results to the data directory.

```sh
python -B -X utf8 descriptors_statistics/scripts/reproduce_Data4_descriptors.py
python -B -X utf8 descriptors_statistics/scripts/reproduce_Data5_statistics.py --dry-run
python -B -X utf8 descriptors_statistics/scripts/reproduce_candidate_sensitivity.py
```

- **Data 4.** The first script recalculates 128 descriptors for each structure and compares them with the supplied matrix. It reads the two response columns from that matrix. They are equal-weight means over 300, 600, 900, 1200 and 1500 K. Match descriptors by the `feature` field in the catalogue.
- **Data 5.** The second script tests Spearman correlations across ten compositions. It uses all 10! label permutations for the electronic response and 100,000 random permutations for the lattice response. Benjamini–Hochberg adjustment is applied separately to the 128 tests for each response. Omit `--dry-run` to write or replace `Supplementary_Data_5.csv` and `Supplementary_Data_5_LOO.csv` in `descriptors_statistics/data/`.
- **F118.** For each composition, F118 is the largest count of retained faces with six or more edges among the 32 M sites. The third script checks this count under two Qhull settings and five area cutoffs. The primary count includes faces with at least 1% of the largest face area at that site.

To export the descriptor matrix, face-signature frequencies and site records (Supplementary Data 4, 6 and 7), run the first command with `--output-dir reproduced/descriptors`. Use a new or empty output directory.

## 2. Complete-cell Voronoi surface area

Obtain `Supplementary_Data_8.zip` from the supplementary files for the paper. Extract its `Supplementary_Data_8/inputs/` directory to `voronoi_surface/inputs/` in your local checkout. Preserve all filenames and subdirectories. For example, `voronoi_surface/inputs/Supplementary_Data_7.csv` and `voronoi_surface/inputs/structures/` must be present. These external inputs and generated outputs are excluded from version control.

```sh
python -B -X utf8 voronoi_surface/scripts/extract_face_areas.py
python -B -X utf8 voronoi_surface/calculate_surface_linear.py
```

The geometry script sums **all faces** of each complete M-only cell and writes its results to `voronoi_surface/reproduced/geometry/`. The 1% threshold applies only to face counts. The statistics script reads the archived site and reference tables in `inputs/` independently of the new geometry output. It evaluates four area measures, fits linear models and performs leave-one-composition-out validation. Results go to `voronoi_surface/reproduced/`. Use a fresh output directory to preserve earlier runs.

## Verification

| Check against the supplementary records | Scope verified |
| --- | --- |
| Descriptor extraction | 1,280 descriptor values, 304 face-signature records and 320 M-site records |
| Association tests | 128 descriptors for each of two responses and 1,280 leave-one-composition-out records |
| F118 sensitivity | 100 combinations of composition, area cutoff and Qhull setting |
| Surface analysis with Supplementary Data 8 | 320 complete cells, 10 composition summaries, 4 regression summaries, 40 omitted-composition fits and 34 cumulative tests |

The checks cover these analyses and the supplied reference data. Neither response had a Benjamini–Hochberg adjusted value below 0.05 in its 128-test family. The surface-area analysis uses separate families of eight and 34 tests.

## License

See the [MIT License](LICENSE).
