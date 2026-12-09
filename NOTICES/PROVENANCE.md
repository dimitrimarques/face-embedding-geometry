# Code provenance

The local extraction uses `libsface-train-torch` commit `7036859c58f972beb8cda6425a8af6e9a2448aac`. The local copy of the selected code was authorized for Phase 2. Public redistribution of internally authored code requires separate authorization from the relevant rights holders. The attached notices apply to reused portions and do not license the new project as a whole.

| Destination | Reference source and symbols | Review before publication |
| --- | --- | --- |
| `models/iresnet.py`, `models/checkpoints.py` | `backbones/iresnet.py` (`IBasicBlock`, `IResNet50`); `models.py` (`build_model`, `load_backbone`) | InsightFace attribution and clearance for local adaptations |
| `losses/adaface.py`, `losses/partial_fc.py` | `losses.py` (`AdaFace`); `partial_fc.py` (native `PartialFCConfig`, `PartialFC`) | AdaFace notice and clearance for native center store |
| `datasets/`, `preprocessing/` | `utils/path_manifest.py` (hashing, TFRecord parser, path validation, record iteration); `data.py` (`read_rgb`, `preprocess_rgb`, indexed batch and dataset contracts); `augment.py` (flip); `IJB_evals.py` (`face_align_landmark`) | Dataset adapter and alignment provenance. Data and protocol files remain local |
| `training/`, `utils/` | `trainer/transface/train_transface.py` (`Trainer`, AMP/native classifier and scheduling branches); `utils/{batch_loader,data_stream,precision,checkpoint,config}.py`; `utils/training_progress.py` | Local trainer and utility clearance |
| `embeddings/` | `evals.py` (`EmbeddingExtractor`, `normalize_fp32`); new storage and orchestration | Local extraction code clearance |
| `verification/` | `utils/standard_verification.py` (BIN and ten-fold accuracy); `utils/folder_verification.py` (LFW pairs, resize and fold ROC); `IJB_evals.py` (metadata contract, weighting, aggregation and block scoring); `utils/{verification_metrics,evaluation_results}.py` (FAR conventions) | Verify the rights chain for the IJB evaluator and prior `libsface-train-advanced` adaptations |
| `configs/training.yaml` | `configs/lightface/iresnet50_adaface.yaml` | Review original recipe provenance |
