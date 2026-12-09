# Face Embedding Geometry

This UFSCar Pattern Recognition project studies the intrinsic dimensionality, geometric preservation and verification performance of 512-dimensional face embeddings. The experiments compare PCA and UMAP with a frozen IResNet-50 trained on Glint360K using AdaFace. The verification benchmarks are LFW, CFP-FP, AgeDB-30 and IJB-C.

[Read the paper](paper/face-embedding-geometry-v0.6.pdf) · [Release v0.1.0](https://github.com/dimitrimarques/face-embedding-geometry/releases/tag/v0.1.0) · [Reproduce the experiments](paper/README.md) · [Code provenance](NOTICES/PROVENANCE.md)

## Selected results

**Geometric preservation.** PCA preserved local neighborhoods and global distance ranks better than the tested UMAP configuration at all five evaluated dimensions on the Glint360K holdout.

[![Trustworthiness at k = 10 and Spearman distance correlation for PCA and UMAP from 16D to 256D on held-out Glint360K identities.](results/figures/confirmatory_geometry.png)](paper/figures/confirmatory_geometry.pdf)

**IJB-C 1:1 verification.** Applying PCA to each image before template aggregation gave 85.38% true acceptance at a false acceptance rate of 10⁻⁶ in 256 dimensions, compared with 83.47% at 512 dimensions. The gap varied across the ROC operating points.

[![IJB-C ROC curves for PCA and UMAP at 128 and 256 dimensions, with the original 512D baseline in both panels.](results/figures/ijbc_image_reduction_roc.png)](paper/figures/ijbc_image_reduction_roc.pdf)

## Installation on Ubuntu

Use Python 3.12 and create an isolated environment. For GPU training, install a PyTorch build compatible with the NVIDIA driver using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Verify `torch.cuda.is_available()` before a CUDA run. CPU supports extraction, verification and small smoke tests.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

`pyproject.toml` declares dependency bounds. Record the resolved environment with `python -m pip freeze`. The CPU smoke environment used Python 3.12.14, PyTorch 2.14.1, NumPy 2.5.4, OpenCV 5.0.0.93, PyYAML 6.0.3, Pandas 3.0.6, scikit-learn 1.9.1, scikit-image 0.26.0, tqdm 4.70.1 and pytest 9.1.1. CUDA AMP accepts `fp16`, `bf16` and `auto`. Deterministic operations are enabled by default, but results can vary by PyTorch build, driver, backend and hardware.

## Prepare local data

Glint360K preparation accepts the reference schema-2 **path-only** TFRecord format. Supply the directory containing `metadata.json`, `labels.tsv` and the declared shard files, plus an external root of prealigned 112 × 112 images. For a multisource manifest, use the exact name of its Glint360K entry. TFRecord is parsed by Python without TensorFlow. Provision the input manifest separately from this package. Embedded-image records and MXNet RecordIO require conversion to the documented path format.

```sh
feg-prepare --manifest "$GLINT_MANIFEST" --source-name "$GLINT_SOURCE_NAME" \
  --source-root "$GLINT_IMAGE_ROOT" --output "$FEG_GLINT_INDEX" --seed 42 \
  --fit "$FIT_IDENTITIES" --validation "$VALIDATION_IDENTITIES" --classification "$TEST_IDENTITIES"
```

Use approved counts for the three holdouts. All remaining identities are assigned to training. The classification partition receives one gallery sample per identity and the remaining samples form its probe. The SQLite index stores the original identities, labels, sample IDs and partition checksums, plus contiguous training IDs and labels. A successful preparation validates source shard checksums, declared sample counts and uniqueness of IDs and paths within the selected source. This excludes overlap by indexed identity and sample within Glint360K. Published benchmark folds do not establish disjoint identities across datasets or across differently named identities.

## Train and extract

Set `FEG_GLINT_INDEX` and `FEG_TRAIN_OUTPUT` to private paths. Select one CUDA device with `runtime.device` or `CUDA_VISIBLE_DEVICES`. A new run needs an empty output directory. Set `runtime.device: cpu` and reduce batch size or set `--max-steps` for local diagnostics.

```sh
feg-train --config configs/training.yaml --max-steps 1
feg-train --config configs/training.yaml --resume "$STANDALONE_CHECKPOINT" --max-steps 1
feg-extract --dataset glint360k --source "$FEG_GLINT_INDEX" --split fit \
  --checkpoint "$CHECKPOINT" --device cuda --output "$PRIVATE_FIT_EMBEDDINGS"
```

An interactive training terminal displays per-epoch progress, ETA, mean loss, sampled top-1 accuracy, learning rate and allocated GPU memory. Use `--no-progress` for periodic JSON output. Per-step JSONL files are written in either mode. In a second terminal, use `feg-progress --config configs/training.yaml` to watch the latest training attempt from its log, including attempts that started without a dashboard. The log viewer reports observed batches and shows GPU allocation as unavailable.

To monitor LFW, CFP-FP and AgeDB-30 after every epoch, add the local BIN paths to the training recipe. Glint360K validation can run at the same epoch boundary.

```yaml
evaluation:
  glint360k: true
  seed: 42
  batch_size: 64
  benchmarks:
    lfw: ${FEG_BENCHMARK_DIR}/lfw.bin
    cfp_fp: ${FEG_BENCHMARK_DIR}/cfp_fp.bin
    agedb_30: ${FEG_BENCHMARK_DIR}/agedb_30.bin
```

The epoch-end JSONL record reports each benchmark under `benchmarks`, with mean and standard deviation of held-out accuracy across ten fixed folds. Inference uses prealigned 112 × 112 images, FP32 embeddings and flip fusion. Report these results as model-selection metrics when they inform early stopping. Use independent data for PCA and UMAP fitting and calibration. Evaluate IJB-C separately with the frozen backbone.

Use `--initialize-from` for a trusted, schema-compatible FP32 IResNet-50 PyTorch checkpoint with matching RGB/BGR input semantics. Resume restores the backbone, AdaFace statistics, centers, optimizers, scheduler, AMP state, data stream and RNG. Use the same training contract and runtime when resuming. Use a fresh output directory if branching from an earlier checkpoint. Checkpoint generations are immutable; periodic checkpoint retention can be configured with `training.checkpoint_keep_last`.

Artifacts contain `raw.npy`, `norms.npy`, `samples.jsonl` and `manifest.json`. Use `EmbeddingStore.unit(rows)` for the primary L2-normalized representation, or add `--store-normalized` to materialize it. Benchmark flip features, when enabled, are stored separately in `flipped.npy`. This keeps raw vectors and original feature norms available. The artifacts contain biometric features and local identifiers and belong outside version control.

## Verify the 512D baseline

- LFW BIN contains ordered, encoded, prealigned 112 × 112 samples and pair labels. Folder input uses person directories, image basenames of the form `Person_Name_0001.jpg` or `.png`, and an externally supplied official `pairs.txt`. The folder path accepts aligned inputs and applies the reference FP32 bilinear resize. The reference squared-L2 threshold grid and ten folds provide the official LFW accuracy separately from the legacy full-set diagnostic.
- IJB-C expects local `IJBC/loose_crop/` and `IJBC/meta/` containing `ijbc_face_tid_mid.txt`, `ijbc_name_5pts_score.txt` and `ijbc_template_pair_label.txt`. The reference similarity transform uses the supplied five landmarks. The default protocol sums original and flipped vectors, applies detector weighting, averages per media, sums per template, L2-normalizes and scores cosine similarity in the supplied pair order.

```sh
feg-extract --dataset lfw-folder --source "$LFW_ROOT" --pairs "$LFW_PAIRS" \
  --checkpoint "$CHECKPOINT" --output "$PRIVATE_LFW_EMBEDDINGS"
feg-verify --directory "$PRIVATE_LFW_EMBEDDINGS" --source "$LFW_ROOT" \
  --pairs "$LFW_PAIRS" --output "$PRIVATE_LFW_RESULTS"
feg-extract --dataset ijbc --source "$IJB_ROOT" --checkpoint "$CHECKPOINT" \
  --output "$PRIVATE_IJBC_EMBEDDINGS"
feg-verify --directory "$PRIVATE_IJBC_EMBEDDINGS" --source "$IJB_ROOT" \
  --output "$PRIVATE_IJBC_RESULTS" --fars 0.00001 0.0001 0.001
```

Verification produces aggregate `metrics.json` and `roc.npz`. The empirical FAR operating points include support and effective FAR. Accuracy at an external threshold requires independent validation calibration via `--threshold`. Keep benchmark test data out of reducer fitting and scoring calibration. Set `evaluation.glint360k: true` for fixed verification pairs from the Glint360K validation split at each epoch boundary. The metrics are written to the training JSONL. Use `feg-validate --config configs/training.yaml --run-dir "$FEG_TRAIN_OUTPUT"` in a separate terminal to watch saved epoch checkpoints, or add `--once` to evaluate only existing checkpoints. It writes aggregate validation JSON files beside the checkpoints. Epoch monitoring also accepts `evaluation.validation_bin` for a separate validation BIN.

## Resource planning

A raw FP32 512D matrix uses 2,048 bytes per sample. Separately materialized unit features or flip features each add another matrix. CPU sparse SGD Partial FC needs two FP32 class matrices for centers and momentum, approximately 1.37 GiB at 360,232 classes. The usual accelerator budget depends on batch size, precision, activations, sampled center rows and the optimizer. Validate VRAM, time and throughput with a small pilot on the target hardware before reserving a full run.

## Phase 4 experiments

Install the research dependencies with `python -m pip install -e '.[research,test]'`. Run each command with a new private output directory, the same frozen checkpoint and the approved preprocessing contract. The initial caps in `configs/experiments.yaml` are pilot settings. No Glint360K training or official benchmark evaluation is run by these examples unless the corresponding data and artifacts are supplied.

```sh
feg-experiment e1 --config configs/experiments.yaml --store "$FIT" --output "$PRIVATE_E1" --seed 42
feg-experiment fit --config configs/experiments.yaml --store "$FIT" --output "$REDUCERS" --seed 42
feg-experiment geometry --config configs/experiments.yaml --store "$CLASSIFICATION" \
  --reducer "$REDUCERS/pca-32" --reducer "$REDUCERS/umap-32" --output "$PRIVATE_E2"
feg-experiment classification --config configs/experiments.yaml --store "$CLASSIFICATION" \
  --validation "$VALIDATION" --reducer "$REDUCERS/pca-32" --reducer "$REDUCERS/umap-32" \
  --output "$PRIVATE_CLASSIFICATION"
feg-experiment verification --config configs/experiments.yaml --store "$BENCHMARK" \
  --source "$BENCHMARK_SOURCE" --validation "$VERIFICATION_VALIDATION" \
  --validation-pairs "$VALIDATION_PAIRS" --reducer "$REDUCERS/pca-32" --output "$PRIVATE_VERIFICATION"
feg-report "$PRIVATE_E1/results.json" "$PRIVATE_E2/results.json" \
  "$PRIVATE_CLASSIFICATION/results.json" "$PRIVATE_VERIFICATION/results.json" --output "$PRIVATE_REPORT"
```

`fit` uses only the designated fit split. Use `--method` or `--dimensions 2 16 32` for a narrower study or a 2D figure. Fit separate reducers for each UMAP target dimension. PCA uses a centered, full SVD without whitening. UMAP exposes `n_neighbors`, `min_dist`, `metric`, `n_epochs`, and `transform_seed` in YAML. The run's `--seed` sets UMAP's `random_state`; UMAP uses random initialization, one worker and the explicit legacy-compatible layout in umap-learn 0.6. The private reducer manifest records the fitting identity hashes, checkpoint, input manifest and package versions. Load joblib files only from trusted local runs.

Raw and L2 are available for E1, E2 and classification. The default is L2. For all image evaluations, use matching flip fusion for fitting and evaluation. Extract Glint360K with `--glint-flip` when comparing to LFW embeddings extracted with flip enabled. Run LFW folder verification with the same `--pairs` argument used for extraction. A validation-pairs CSV has columns `left,right,label` with sample IDs from its own independent embedding store and binary labels matching declared identities. Never calibrate on the official benchmark pairs. The official 512D baseline remains available as a separate report. The fixed externally calibrated threshold is applied to the official pairs in order, with per-fold held-out accuracy for LFW.

The paper's IJB-C experiment projects image embeddings before aggregation. Run the [paper's reproduction script](paper/README.md#ijb-c-image-level-reduction) with authorized local data and the frozen image-level reducers.

The `feg-experiment verification` command also supports IJB-C projection after flip fusion, detection weighting, media averaging, template summation and L2 normalization. This mode requires **both** a compatible independent template fit store and a compatible independent template validation store. Private organizers can write these via `embeddings.storage.save_batches` using `representation_level: template`, `split: fit` or `validation`, a distinct dataset name, the same checkpoint SHA-256 and `template_aggregation` with boolean keys `flip`, `norm_score` and `detector_score`. Supply only authorized, aggregated templates with unique sample IDs and identity labels. Use `fit --level template` for those reducers. Cross-dataset identity overlap must be assessed separately.

### Metrics

- **Intrinsic dimension.** TwoNN fits a slope through the origin to `-log(1-F)` against `log(r₂/r₁)`, after trimming the configured upper tail. The reported Levina–Bickel variant averages the finite-sample-corrected local estimates `(k-2) / Σ(j=1..k-1) log(rₖ/rⱼ)`. Exact duplicate rows are excluded from neighbor estimates and counted. The centered covariance spectrum retains multiplicity. Its participation ratio is `(Σλ)² / Σλ²`. Cumulative explained variance measures the fraction of variance captured by the leading directions. [TwoNN paper](https://www.nature.com/articles/s41598-017-11873-y) · [Levina–Bickel paper](https://papers.nips.cc/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html)
- **Geometry.** Trustworthiness penalizes newly introduced neighbors by their original rank excess over `k`; continuity reverses the two spaces. The shared-neighbor count divided by `k` gives overlap. Neighbor ranks are exact within the shared subset, excluding the point itself and resolving ties by row order. Global Spearman compares pair-distance ranks. Normalized Stress is `sqrt(Σ(d-s d′)² / Σd²)` with `s = Σ(d d′) / Σ(d′²)`, a least-squares global scale. Degenerate statistics are omitted or recorded as null. Pair-distance samples and neighborhood subsets are shared across methods.
- **Class separability.** Silhouette uses `(b-a)/max(a,b)` with mean distance `a` to the same class and minimum mean distance `b` to any other class. Singleton contributions are zero. Genuine and impostor pairs are sampled with replacement, uniformly within each of the two groups. Report their mean distances, the inter/intra ratio and binned cosine similarity or negative Euclidean distance. Histograms for Euclidean scores use per-representation bin ranges.
- **Classification and verification.** k-NN selects by validation Macro-F1, with deterministic ties, then reports accuracy, Macro-F1 and balanced accuracy on the separate gallery/probe set. Verification selects cosine or negative Euclidean scoring by validation balanced accuracy and freezes its threshold before scoring the benchmark. Empirical TAR@FAR comes from the official test ROC for a fixed score function. It reports only supported FARs and includes actual FAR and comparison counts. EER interpolates the ROC crossing with `FAR = 1 - TAR`.
- **Reporting.** Repeated runs use separate `--seed` values and output directories. Summary CSV, JSON and LaTeX report means and Student-t intervals across distinct seed configurations when repeated, conditional on the available sample and checkpoint. These intervals describe between-run variability and do not estimate population uncertainty or treat individual verification pairs as independent. Publication figures are generated in PDF, SVG and PNG. Review aggregate figures and tables before publication. Keep 2D projections, reducers and all individual artifacts private. JSON logs include elapsed wall time and cumulative peak process RSS on Linux.
