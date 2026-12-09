"""Command line entry points for standalone Phase 2 workflows."""

import argparse
import json

from .datasets.partitions import PURPOSES, prepare_glint


def prepare_main():
    parser = argparse.ArgumentParser(description="Build identity-disjoint Glint360K partitions.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    for name in PURPOSES[1:]:
        parser.add_argument(f"--{name}", type=int, required=True, help=f"Number of {name} identities")
    args = vars(parser.parse_args())
    print(json.dumps(prepare_glint(**args), indent=2))


def train_main():
    parser = argparse.ArgumentParser(description="Train IResNet-50 with AdaFace and native Partial FC.")
    parser.add_argument("--config", required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume")
    source.add_argument("--initialize-from")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--no-progress", action="store_true", help="Print periodic JSON instead of the terminal dashboard")
    args = parser.parse_args()
    from .training.engine import Trainer
    from .utils.config import load_config

    with Trainer(load_config(args.config), resume=args.resume, initialize_from=args.initialize_from) as trainer:
        print(trainer.run(args.max_steps, show_progress=False if args.no_progress else None))


def _benchmark_inputs(parser):
    parser.add_argument("--source", required=True, help="Local SQLite index, benchmark BIN or dataset root")
    parser.add_argument("--pairs", help="Path to the reference LFW pairs.txt for folder input")
    parser.add_argument("--output", required=True, help="New private output directory")


def extract_main():
    parser = argparse.ArgumentParser(description="Extract and persist raw 512D embeddings and their norms.")
    parser.add_argument("--dataset", required=True, choices=("glint360k", "lfw-bin", "lfw-folder", "ijbc"))
    _benchmark_inputs(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=PURPOSES)
    parser.add_argument("--source-root", help="Relocate the Glint360K image root")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0, help="IJB-C preprocessing threads")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--glint-flip", action="store_true", help="Store separate flipped representations for Glint360K")
    parser.add_argument("--no-flip", dest="flip", action="store_false")
    parser.add_argument("--store-normalized", action="store_true")
    args = parser.parse_args()
    if (args.dataset == "glint360k") != (args.split is not None):
        parser.error("--split is required for Glint360K and reserved for that dataset")
    if (args.dataset == "lfw-folder") != (args.pairs is not None):
        parser.error("--pairs is required for LFW folder input and reserved for that dataset")
    if args.glint_flip and args.dataset != "glint360k":
        parser.error("--glint-flip is reserved for Glint360K")
    from .embeddings.extraction import extract

    result = extract(**vars(args))
    print(json.dumps(result, indent=2))


def verify_main():
    parser = argparse.ArgumentParser(description="Evaluate original LFW or IJB-C 1:1 verification.")
    _benchmark_inputs(parser)
    parser.add_argument("--directory", required=True, help="Private embedding artifact directory")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--fars", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    parser.add_argument("--min-tail-count", type=int, default=10)
    parser.add_argument("--threshold", type=float, help="Externally calibrated similarity threshold")
    parser.add_argument("--norm-score", action="store_true", help="Normalize IJB-C image features before aggregation")
    parser.add_argument("--no-detector-score", dest="detector_score", action="store_false")
    from .verification.runner import evaluate

    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
