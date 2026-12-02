# Face Embedding Geometry

Phase 2 supplies an independent PyTorch pipeline for a fixed IResNet-50/AdaFace backbone, Glint360K partitioning and embedding extraction, and LFW and IJB-C 1:1 verification. The scientific checkpoint and the PCA, UMAP, intrinsic dimension, geometry and classification experiments are pending. See [code provenance](NOTICES/PROVENANCE.md) for reuse and publication status.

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

Verification produces aggregate `metrics.json` and `roc.npz`. The empirical FAR operating points include support and effective FAR. Accuracy at an external threshold requires independent validation calibration via `--threshold`. Neither benchmark test set may be used to fit reducers, select scoring or choose hyperparameters. The planned IJB-C reduction applies after template aggregation and requires fitting templates from an approved independent source. Optional epoch monitoring accepts `evaluation.validation_bin` for a separate validation BIN. Keep official benchmark test data outside training and model selection.

## Resource planning

A raw FP32 512D matrix uses 2,048 bytes per sample. Separately materialized unit features or flip features each add another matrix. CPU sparse SGD Partial FC needs two FP32 class matrices for centers and momentum, approximately 1.37 GiB at 360,232 classes. The usual accelerator budget depends on batch size, precision, activations, sampled center rows and the optimizer. Validate VRAM, time and throughput with a small pilot on the target hardware before reserving a full run.
