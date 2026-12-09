# Face Embedding Geometry — manuscript v0.6

Manuscript and aggregate verification materials for the UFSCar Pattern Recognition course.

## Build

Run latexmk -pdf main.tex or tectonic main.tex from this directory. The vector figures are in figures/ and aggregate data and protocol records are in results/.

## Reproducibility

The confirmatory protocol and configuration record the software revision, checkpoint SHA-256, fitting design, seeds and primary contrast. The CSV contains per-seed aggregate metrics, and the summary JSON includes the identity-bootstrap interval and measured resources. The provenance file records hashes of the underlying evidence. With authorized access to the private embedding stores and frozen checkpoint, use the e1, fit, geometry, classification and verification subcommands of feg-experiment with the recorded configuration and seeds. The CFP-FP and AgeDB-30 extension reuses the confirmatory reducers and the Glint360K calibration pairs. Its aggregate metrics, provenance, and original ten-fold baselines are included in the cfpfp_agedb30 files under results/. Restricted biometric data and model weights are maintained separately.

## Submission metadata

Confirm the funding statement and record the public repository URL after release approval.

## IJB-C image-level reduction

Table 8 and the corresponding ROC figure compare the epoch 9 original baseline with PCA and UMAP at 128D and 256D. The aggregate results and exact reducer checksums are in the `ijbc_image_reduction` files under `results/`. The evaluator reuses the project's validated image weighting, media/template pooling and official pair scoring. With the package installed and access to local authorized data, run `python reproduce/evaluate_ijbc_image.py --help`. Use the same arguments for all stages. Run `prepare` once with a fresh private cache directory and existing private output directory, then `original`, followed by `pca` and `umap` with each combination of `--width 128|256` and `--seed 42|43|44`. The `--source` argument points to the local directory containing `IJBC/`, and `--reference` points to the original epoch 9 metrics JSON covering FAR 1e-6 through 1e-3.
