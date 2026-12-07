import argparse
import os
import sys
import textwrap
from pathlib import Path


def _get_project_dir() -> str:
    cwd = os.getcwd()
    head = cwd
    proj_dir = ""
    while head and head != os.sep:
        head, tail = os.path.split(head)
        if tail == "reranker":
            proj_dir = os.path.join(head, tail)
            break
    return proj_dir


proj_dir = _get_project_dir()
for path in ("src/main/python/movie_lens_reranker", "src/test/python/movie_lens_reranker"):
    target_path = str(Path(os.path.join(proj_dir, path)).resolve())
    if target_path not in sys.path:
        sys.path.append(target_path)

from PipelineRunner import *


def _str_to_bool(val: str) -> bool:
    if isinstance(val, bool):
        return val
    val_lower = val.strip().lower()
    if val_lower in ("true", "1", "yes", "y"):
        return True
    if val_lower in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: '{val}'")


if __name__ == "__main__":
    epilog = textwrap.dedent(r"""
        Example Uses:
          Make sure the reranker conda env is active and cd to the base of the project.

          Export the local test checkpoint:
            python3 src/test/python/movie_lens_reranker/write_exports.py \
              --checkpoint_dir="./bin/tiny3/portable_best_hpo_checkpoint" \
              --output_dir="./bin/exports" \
              --export_fp32=true \
              --export_sq_w8a8=true \
              --export_awq_w4a16=true \
              --is_unit_test=true

          Export the trained qwen-ranker checkpoint:
            python3 src/test/python/movie_lens_reranker/write_exports.py \
              --checkpoint_dir="../TMP_RERANKER/TMP15/portable_best_hpo_checkpoint" \
              --output_dir="./bin/exports" \
              --export_fp32=true \
              --export_sq_w8a8=true \
              --export_awq_w4a16=true \
              --is_unit_test=false
    """)
    parser = argparse.ArgumentParser(
        description="Export a trained portable reranker checkpoint to Triton ONNX bundles.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--is_unit_test",
        nargs="?",
        const=True,
        default=False,
        type=_str_to_bool,
        help="If True, uses DataSize.TINY3 and 2-layer CPU config; defaults to False.",
    )
    parser.add_argument(
        "--export_fp32",
        nargs="?",
        const=True,
        default=True,
        type=_str_to_bool,
        help="If True, exports an FP32 ONNX model.",
    )
    parser.add_argument(
        "--export_sq_w8a8",
        nargs="?",
        const=True,
        default=True,
        type=_str_to_bool,
        help="If True, exports a SmoothQuant W8A8 ONNX model.",
    )
    parser.add_argument(
        "--export_awq_w4a16",
        nargs="?",
        const=True,
        default=True,
        type=_str_to_bool,
        help="If True, exports an AWQ W4A16 ONNX model.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        nargs="?",
        default=None,
        type=str,
        help="Path to portable checkpoint directory (defaults to runner's portable HPO/train checkpoint).",
    )
    parser.add_argument(
        "--output_dir",
        nargs="?",
        default=get_output_dir(),
        type=str,
        help="Directory where Triton ONNX export subdirectories will be written.",
    )

    args, _ = parser.parse_known_args()
    pipeline_runner = PipelineRunner(is_unit_test=args.is_unit_test, seed=1234)

    checkpoint_dir = args.checkpoint_dir
    if checkpoint_dir is None:
        if os.path.exists(pipeline_runner.portable_best_hpo_ckpt_dir):
            checkpoint_dir = pipeline_runner.portable_best_hpo_ckpt_dir
        else:
            checkpoint_dir = pipeline_runner.portable_ckpt_dir

    if not os.path.exists(checkpoint_dir):
        raise ValueError(f"checkpoint_dir not found: {checkpoint_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    exported = {}
    if args.export_fp32:
        exported["fp32"] = pipeline_runner.make_fp32_export(
            checkpoint_dir, args.output_dir
        )
    if args.export_sq_w8a8:
        exported["smoothquant_w8a8"] = pipeline_runner.make_smoothquant_w8a8_export(
            checkpoint_dir, args.output_dir
        )
    if args.export_awq_w4a16:
        exported["awq_w4a16"] = pipeline_runner.make_awq_w4a16_export(
            checkpoint_dir, args.output_dir
        )

    for mode_name, onnx_path in exported.items():
        print(f"[write_exports] {mode_name}: {onnx_path}", flush=True)
