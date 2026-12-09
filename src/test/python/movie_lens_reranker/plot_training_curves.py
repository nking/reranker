import argparse
import json
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

epilog = textwrap.dedent(r"""
    Reads in history metrics, hyperparameters, test_metrics_history.json, and
    test_diagnostics.json, and makes plots of training and validation curves
    alongside both Full Test and Natural Top-19 Test markers.
    Writes images to <input-dir>/training_metrics_pngs

    Example Usages:
      Make sure the reranker conda env is active and cd to the base of the project.

      Write curves for the HPO results and default working directory:
        python3 src/test/python/movie_lens_reranker/plot_training_curves.py \
          --plot-hpo-files="true"

      Write curves for the Train results and a given working directory on Kaggle w.r.t. reranker dir:
        python3 src/test/python/movie_lens_reranker/plot_training_curves.py \
          --plot-hpo-files="false" \
          --input-dir="../full/"

      Write curves for the Train results and a local working directory w.r.t. reranker dir:
        python3 src/test/python/movie_lens_reranker/plot_training_curves.py \
          --plot-hpo-files="false" \
          --input-dir="../TMP_RERANKER/TMP15/full"
""")

"""
definitions:
- Stage 2 "miss":
  a row query is dropped if the ground truth positive had an
  s2_rank=20 (all negatives scored better than the positive).
     s2_rank = (cscores > pos_scores[:, None]).sum(axis=1) + 1
  ==> these are filtered out in train and val datasets in PipelineRunner. <==
  ==> the test dataset labeled nat-19 also filter out these Stage2 misses <==
    - removing these prevents a learning chosrtcut that was occuring
      when the model would pick this bad samples and artificially inflate
      the tail metrics.
- Natural Stage 2 "hit:
  a row query positive has higher score than at least one of
  the 19 negatives.
- Stage 2 "miss" kept as an "injected" positive

the full test dataset (the one that is not labeled nat-19)
doesn't have any queries filtered
   and so may contain the "stage 2 misses" and those are then called
   injected positives.
   The full test split is n=48_285 examples.
   n=33_289 (68.9%) are Natural Stage 2 "hits".
   n=14_996 (31.1%) are Stage 2 "miss" kept as injected positives.
   
Use the nat-19 as the metric for the model generalization.  It's distribution should
more closely match production for not having stage 2 misses.

use post_training_analysis.rs (in ranker's inference_src) for end-to-end funnel evaluation
"""

def _get_project_dir() -> str:
    cwd = os.getcwd()
    head = cwd
    proj_dir = ""
    while head and head != os.sep:
        head, tail = os.path.split(head)
        if tail:
            if tail == "reranker":
                proj_dir = os.path.join(head, tail)
                break
    return proj_dir


proj_dir = _get_project_dir()
for path in ("src/main/python/movie_lens_reranker", "src/test/python/movie_lens_reranker"):
    target_path = os.path.join(proj_dir, path)
    target_path = str(Path(target_path).resolve())
    if target_path not in sys.path:
        sys.path.append(target_path)


def _str_to_bool(val: str) -> bool:
    if isinstance(val, bool):
        return val
    val_lower = val.strip().lower()
    if val_lower in ("true", "1", "yes", "y"):
        return True
    if val_lower in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: '{val}'")


try:
    from helper import *  # noqa: F401,F403
except ImportError:
    pass


# ========================
def exponential_smoothing(
    scalars: Sequence[float], weight: float = 0.6
) -> List[float]:
    """
    Applies exponential smoothing matching `test_plot_training_curves.py`:
    EMA_t = (1 - weight) * EMA_{t-1} + weight * x_t
    """
    smoothed: List[float] = []
    if not scalars:
        return smoothed
    last = float(scalars[0])
    smoothed.append(last)
    for current in scalars[1:]:
        smoothed_val = (1.0 - weight) * last + weight * float(current)
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed


def calc_random_softmax_loss(num_candidates: int) -> float:
    return float(np.log(num_candidates))


def calc_random_focal_loss(
    num_candidates: int, focal_gamma: float = 0.0
) -> float:
    p_rand = 1.0 / float(num_candidates)
    return float(((1.0 - p_rand) ** focal_gamma) * np.log(num_candidates))


def calc_random_ndcg(k: int, pool_size: int) -> float:
    k_eff = min(k, pool_size)
    s = np.sum([1.0 / np.log2(r + 1) for r in range(1, k_eff + 1)])
    return float(s / pool_size)


def calc_random_recall(k: int, pool_size: int) -> float:
    return float(min(k, pool_size) / pool_size)


def calc_random_precision(k: int, pool_size: int) -> float:
    return float(1.0 / pool_size)


def calc_random_mrr(k: int, pool_size: int) -> float:
    k_eff = min(k, pool_size)
    s = np.sum([1.0 / r for r in range(1, k_eff + 1)])
    return float(s / pool_size)


def load_hyperparams_dict(file_path: str) -> Dict[str, Any]:
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def extract_natural_test_metrics(
    diagnostics_payload: Optional[Dict[str, Any]],
    primary_variant: Optional[str] = None,
    eval_top_k: int = 5,
    tier_weights: Sequence[float] = (0.28, 0.34, 0.38),
) -> Tuple[Dict[str, float], Optional[str]]:
    """
    Extracts apples-to-apples Natural Top-(M-1) Test metrics from `test_diagnostics.json`
    (or `test_metrics_history.json["diagnostics"]`) for the primary exported variant,
    mapping them onto the exact same normalized scalar names as validation curves.
    """
    if not isinstance(diagnostics_payload, dict) or not diagnostics_payload:
        return {}, None

    preferred_order: List[str] = []
    if primary_variant and primary_variant in diagnostics_payload:
        preferred_order.append(primary_variant)
    for fallback_v in ("awq_w4a16", "fp32", "smoothquant_w8a8"):
        if fallback_v in diagnostics_payload and fallback_v not in preferred_order:
            preferred_order.append(fallback_v)

    chosen_variant: Optional[str] = None
    var_diag: Dict[str, Any] = {}
    for v in preferred_order:
        cand = diagnostics_payload.get(v)
        if isinstance(cand, dict) and (
            cand.get("natural_vs_injected_breakdown")
            or cand.get("reordering_vs_stage2")
        ):
            chosen_variant = v
            var_diag = cand
            break

    if chosen_variant is None:
        return {}, None

    out: Dict[str, float] = {}
    k = int(eval_top_k)

    nat_brk = var_diag.get("natural_vs_injected_breakdown") or {}
    nat_all = nat_brk.get("natural_top_m_minus_1") or {}
    if nat_all.get("n", 0) > 0:
        if f"rr_ndcg@{k}" in nat_all:
            out[f"ndcg@{k}"] = float(nat_all[f"rr_ndcg@{k}"])
        if f"rr_recall@{k}" in nat_all:
            rec_val = float(nat_all[f"rr_recall@{k}"])
            out[f"recall@{k}"] = rec_val
            out[f"precision@{k}"] = round(rec_val / float(max(1, k)), 5)
        if f"rr_mrr@{k}" in nat_all:
            out[f"mrr@{k}"] = float(nat_all[f"rr_mrr@{k}"])
        if f"s2_ndcg@{k}" in nat_all:
            out[f"s2_ndcg@{k}"] = float(nat_all[f"s2_ndcg@{k}"])
        if f"delta_ndcg@{k}" in nat_all:
            out[f"delta_ndcg_vs_s2@{k}"] = float(nat_all[f"delta_ndcg@{k}"])
        if "rr_p1" in nat_all:
            out["precision@1"] = float(nat_all["rr_p1"])
        if "win_rate" in nat_all:
            out["win_rate_vs_s2"] = float(nat_all["win_rate"])
        if "loss_rate" in nat_all:
            out["loss_rate_vs_s2"] = float(nat_all["loss_rate"])
        if "net_win_rate" in nat_all:
            out["net_win_rate_vs_s2"] = float(nat_all["net_win_rate"])

    # Per-tier Natural Top-19 NDCG@K & Recall@K + exact Composite / Balanced NDCG@K
    tier_map = [
        (0, "natural_head", "head"),
        (1, "natural_torso", "torso"),
        (2, "natural_tail", "tail"),
    ]
    weighted_sum = 0.0
    active_w_sum = 0.0
    tw = [float(x) for x in tier_weights] if len(tier_weights) == 3 else [0.28, 0.34, 0.38]
    for tid, brk_key, tier_name in tier_map:
        t_block = nat_brk.get(brk_key) or {}
        if t_block.get("n", 0) > 0:
            if f"rr_ndcg@{k}" in t_block:
                t_val = float(t_block[f"rr_ndcg@{k}"])
                out[f"ndcg_{tier_name}@{k}"] = t_val
                weighted_sum += tw[tid] * t_val
                active_w_sum += tw[tid]
            if f"rr_recall@{k}" in t_block:
                out[f"recall_{tier_name}@{k}"] = float(t_block[f"rr_recall@{k}"])

    if active_w_sum > 0.0:
        total_w = float(sum(tw))
        comp_ndcg = weighted_sum * (total_w / active_w_sum)
        out[f"composite_ndcg@{k}"] = round(comp_ndcg, 5)
        if f"ndcg@{k}" in out:
            out[f"balanced_ndcg@{k}"] = round(0.5 * out[f"ndcg@{k}"] + 0.5 * comp_ndcg, 5)

    reord_nat = (var_diag.get("reordering_vs_stage2") or {}).get("natural_top_m_minus_1") or {}
    if reord_nat.get("n", 0) > 0:
        reord_key_map = {
            f"rr_ndcg@{k}": f"ndcg@{k}",
            f"s2_ndcg@{k}": f"s2_ndcg@{k}",
            f"delta_ndcg@{k}": f"delta_ndcg_vs_s2@{k}",
            "win_rate": "win_rate_vs_s2",
            "tie_rate": "tie_rate_vs_s2",
            "loss_rate": "loss_rate_vs_s2",
            "net_win_rate": "net_win_rate_vs_s2",
            f"top{k}_promo_rate": f"top{k}_promo_rate",
            f"top{k}_demo_rate": f"top{k}_demo_rate",
            "s2_spearman_rho": "s2_spearman_rho",
            f"s2_top{k}_jaccard": f"s2_top{k}_jaccard",
        }
        for src_k, dst_k in reord_key_map.items():
            if src_k in reord_nat and dst_k not in out:
                out[dst_k] = float(reord_nat[src_k])

        # Exact algebraic recovery of Natural Top-19 recall@K & precision@K for already-saved
        # `test_diagnostics.json` files created before `rr_recall@K` was added to `_slice_stats`:
        #   n_s2_inside  = n_demoted / demo_rate
        #   n_s2_outside = n_promoted / promo_rate  (with n_s2_inside + n_s2_outside == n)
        #   recall@K     = (n_s2_inside - n_demoted + n_promoted) / n
        if f"recall@{k}" not in out:
            n_nat = int(reord_nat.get("n", 0))
            n_promo = reord_nat.get(f"n_top{k}_promoted")
            n_demo = reord_nat.get(f"n_top{k}_demoted")
            p_rate = reord_nat.get(f"top{k}_promo_rate")
            d_rate = reord_nat.get(f"top{k}_demo_rate")
            if (
                n_nat > 0
                and n_promo is not None
                and n_demo is not None
                and p_rate is not None
                and d_rate is not None
            ):
                n_in_est: Optional[float] = None
                if d_rate > 0.0 and p_rate > 0.0:
                    est_in = float(n_demo) / float(d_rate)
                    est_out = float(n_promo) / float(p_rate)
                    if abs((est_in + est_out) - n_nat) <= max(3.0, 0.005 * n_nat):
                        # Use the higher-count denominator for tighter rounding precision
                        n_in_est = round(est_in) if n_demo >= n_promo else (n_nat - round(est_out))
                elif d_rate > 0.0 and int(n_promo) == 0:
                    n_in_est = round(float(n_demo) / float(d_rate))
                elif p_rate > 0.0 and int(n_demo) == 0:
                    n_in_est = n_nat - round(float(n_promo) / float(p_rate))

                if n_in_est is not None and 0 <= n_in_est <= n_nat:
                    rec_recovered = float(n_in_est - int(n_demo) + int(n_promo)) / float(n_nat)
                    rec_recovered = min(1.0, max(0.0, rec_recovered))
                    out[f"recall@{k}"] = round(rec_recovered, 5)
                    out[f"precision@{k}"] = round(rec_recovered / float(max(1, k)), 5)

    cal_nat = var_diag.get("calibration_natural_top_m_minus_1") or {}
    if cal_nat:
        if "mean_top1_confidence" in cal_nat:
            out["cand_top1_prob"] = float(cal_nat["mean_top1_confidence"])
        if "top1_accuracy" in cal_nat and "precision@1" not in out:
            out["precision@1"] = float(cal_nat["top1_accuracy"])

    return out, chosen_variant


def list_reranker_metrics(log_history: List[Dict[str, Any]]) -> List[str]:
    """Discovers normalized metric names from Hugging Face Trainer `log_history`."""
    ignored_exact = {
        "epoch",
        "step",
        "learning_rate",
        "grad_norm",
        "train_runtime",
        "train_samples_per_second",
        "train_steps_per_second",
        "train_loss",
        "total_flos",
        "lora_update_norm_early",
        "lora_update_norm_mid",
        "lora_update_norm_late",
        "lora_effective_rank_ratio",
        "projector_weight_norm",
    }
    seen = set()
    ordered: List[str] = []
    for entry in log_history:
        for key in entry.keys():
            if (
                key in ignored_exact
                or "runtime" in key
                or "per_second" in key
                or key.startswith("final_")
            ):
                continue
            norm = re.sub(r"^(train_|eval_|val_|test_)", "", key)
            if norm not in seen:
                seen.add(norm)
                ordered.append(norm)
    return ordered


def read_reranker_metric_series(
    log_history: List[Dict[str, Any]],
    test_metrics_dict: Optional[Dict[str, Any]],
    scalar_name: str,
    test_natural_metrics_dict: Optional[Dict[str, Any]] = None,
) -> Tuple[
    List[int],
    List[float],
    List[int],
    List[float],
    Optional[List[int]],
    Optional[List[float]],
    Optional[List[int]],
    Optional[List[float]],
]:
    """
    Extracts aligned step indices and values for train, validation, full test,
    and natural top-19 test from Trainer `log_history`, `test_metrics_history.json`,
    and `test_diagnostics.json`.
    """
    prefixed_train_key = f"train_{scalar_name}"
    eval_key = f"eval_{scalar_name}"

    train_by_step: Dict[int, float] = {}
    eval_by_step: Dict[int, float] = {}

    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue
        step = int(step)
        if prefixed_train_key in entry and entry[prefixed_train_key] is not None:
            train_by_step[step] = float(entry[prefixed_train_key])
        elif scalar_name in entry and entry[scalar_name] is not None:
            train_by_step[step] = float(entry[scalar_name])
        if eval_key in entry and entry[eval_key] is not None:
            # Keep periodic in-training eval at each step (skip duplicate final evaluate())
            if step not in eval_by_step:
                eval_by_step[step] = float(entry[eval_key])

    all_steps = sorted(set(train_by_step.keys()) | set(eval_by_step.keys()))
    step_to_idx = {s: idx for idx, s in enumerate(all_steps)}

    train_steps = [step_to_idx[s] for s in all_steps if s in train_by_step]
    train_values = [train_by_step[s] for s in all_steps if s in train_by_step]

    val_steps = [step_to_idx[s] for s in all_steps if s in eval_by_step]
    val_values = [eval_by_step[s] for s in all_steps if s in eval_by_step]

    test_steps: Optional[List[int]] = None
    test_values: Optional[List[float]] = None
    if test_metrics_dict and scalar_name in test_metrics_dict:
        val = test_metrics_dict[scalar_name]
        if val is not None:
            test_steps = [len(all_steps)]
            test_values = [float(val)]

    test_nat_steps: Optional[List[int]] = None
    test_nat_values: Optional[List[float]] = None
    if test_natural_metrics_dict and scalar_name in test_natural_metrics_dict:
        nat_val = test_natural_metrics_dict[scalar_name]
        if nat_val is not None:
            test_nat_steps = [len(all_steps)]
            test_nat_values = [float(nat_val)]

    return (
        train_steps,
        train_values,
        val_steps,
        val_values,
        test_steps,
        test_values,
        test_nat_steps,
        test_nat_values,
    )


def generate_reranker_chart(
    log_history: List[Dict[str, Any]],
    test_metrics_dict: Optional[Dict[str, Any]],
    irred_err_dict: Optional[Dict[str, Any]],
    random_metric: Optional[float],
    scalar_name: str,
    output_path: str,
    smoothing_weight: float = 0.6,
    display_in_notebook: bool = True,
    test_natural_metrics_dict: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """
    Generates a PNG chart and companion JSON summary matching `generate_tensorboard_chart`
    from `test_plot_training_curves.py`, enhanced with an apples-to-apples `test (nat-19)`
    marker when available from `test_diagnostics.json`.
    """
    (
        train_steps,
        train_values,
        val_steps,
        val_values,
        test_steps,
        test_values,
        test_nat_steps,
        test_nat_values,
    ) = read_reranker_metric_series(
        log_history=log_history,
        test_metrics_dict=test_metrics_dict,
        scalar_name=scalar_name,
        test_natural_metrics_dict=test_natural_metrics_dict,
    )

    if not train_values and not val_values and not test_values and not test_nat_values:
        print(f"Could not load data for '{scalar_name}'. Skipping.")
        return None

    is_loss = "loss" in scalar_name

    train_smoothed = exponential_smoothing(train_values, smoothing_weight)
    val_smoothed = exponential_smoothing(val_values, smoothing_weight)
    test_smoothed = (
        exponential_smoothing(test_values, smoothing_weight)
        if test_values
        else []
    )
    test_nat_smoothed = (
        exponential_smoothing(test_nat_values, smoothing_weight)
        if test_nat_values
        else []
    )

    # --- Dynamic Bounds Logic ---
    bound_val = None
    bound_moe = None
    bound_label = "irred error" if is_loss else "ceiling"

    if irred_err_dict is not None:
        bound_val = (
            irred_err_dict.get("irred_error")
            if is_loss
            else irred_err_dict.get("ceiling")
        )
        bound_moe = irred_err_dict.get("margin_of_error_on_irred_err")

    # High-contrast color scheme matching ranker plots
    train_color = "#1f77b4"
    train_color_faded = "rgba(174, 199, 232, 0.75)"
    val_color = "#ff7f0e"
    val_color_faded = "rgba(255, 187, 120, 0.75)"
    test_nat_color = "#9467bd"  # purple diamond for Natural Top-19 Test
    test_color = "#d62728"      # red circle for Full Test (All Rows)
    bound_color = "#2ca02c"
    random_color = "#000000"

    latest_test_step = test_steps[-1] if test_steps else None
    latest_test_value = test_values[-1] if test_values else None
    latest_test_smoothed = test_smoothed[-1] if test_smoothed else None

    latest_test_nat_step = test_nat_steps[-1] if test_nat_steps else None
    latest_test_nat_value = test_nat_values[-1] if test_nat_values else None
    latest_test_nat_smoothed = test_nat_smoothed[-1] if test_nat_smoothed else None

    has_nat_row = latest_test_nat_value is not None
    n_rows_est = 4 + int(has_nat_row) + int(random_metric is not None)
    table_px = 36 + n_rows_est * 28
    plot_px = 295
    fig_height = plot_px + table_px + 90
    plot_frac = plot_px / float(plot_px + table_px)

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[plot_frac, 1.0 - plot_frac],
        vertical_spacing=0.08,
        specs=[[{"type": "xy"}], [{"type": "table"}]],
    )

    # Raw (faded) and Smoothed (solid) Train Curves
    if train_steps:
        fig.add_trace(
            go.Scatter(
                x=train_steps,
                y=train_values,
                mode="lines",
                line=dict(color=train_color_faded, width=1.6),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=train_steps,
                y=train_smoothed,
                mode="lines",
                line=dict(color=train_color, width=3.2),
                name="train",
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    # Raw (faded) and Smoothed (solid) Validation Curves
    if val_steps:
        fig.add_trace(
            go.Scatter(
                x=val_steps,
                y=val_values,
                mode="lines",
                line=dict(color=val_color_faded, width=1.6),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=val_steps,
                y=val_smoothed,
                mode="lines",
                line=dict(color=val_color, width=3.2),
                name="validation",
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    # Full Test Marker (red circle)
    if latest_test_step is not None and latest_test_value is not None:
        fig.add_trace(
            go.Scatter(
                x=[latest_test_step],
                y=[latest_test_value],
                mode="markers",
                marker=dict(
                    color=test_color,
                    symbol="circle",
                    size=10,
                    line=dict(color="white", width=1.0),
                ),
                name="test (all)",
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    # Natural Top-19 Test Marker (purple diamond — apples-to-apples with Train/Val)
    if latest_test_nat_step is not None and latest_test_nat_value is not None:
        fig.add_trace(
            go.Scatter(
                x=[latest_test_nat_step],
                y=[latest_test_nat_value],
                mode="markers",
                marker=dict(
                    color=test_nat_color,
                    symbol="diamond",
                    size=11,
                    line=dict(color="white", width=1.0),
                ),
                name="test (nat-19)",
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    all_x = (
        train_steps
        + val_steps
        + ([latest_test_step] if latest_test_step is not None else [])
        + ([latest_test_nat_step] if latest_test_nat_step is not None else [])
    )
    max_x = max(all_x) if all_x else 1
    x_min, x_max = -0.6, max_x + 0.7

    # Horizontal Green Dashed Line for Ceiling / Irreducible Error
    if bound_val is not None:
        fig.add_shape(
            type="line",
            x0=x_min,
            x1=x_max,
            y0=bound_val,
            y1=bound_val,
            line=dict(color=bound_color, width=2.0, dash="dash"),
            row=1,
            col=1,
        )
        if bound_moe is not None:
            fig.add_shape(
                type="rect",
                x0=x_min,
                x1=x_max,
                y0=bound_val - bound_moe,
                y1=bound_val + bound_moe,
                fillcolor="rgba(44, 160, 44, 0.15)",
                line_width=0,
                row=1,
                col=1,
            )

    # Horizontal Black Dotted Line for Random Metric
    if random_metric is not None:
        fig.add_shape(
            type="line",
            x0=x_min,
            x1=x_max,
            y0=random_metric,
            y1=random_metric,
            line=dict(color=random_color, width=1.8, dash="dot"),
            row=1,
            col=1,
        )

    all_values = (
        train_values
        + val_values
        + train_smoothed
        + val_smoothed
        + ([latest_test_value] if latest_test_value is not None else [])
        + ([latest_test_nat_value] if latest_test_nat_value is not None else [])
    )
    if all_values:
        y_min, y_max = min(all_values), max(all_values)
        span = max(y_max - y_min, 0.01)
        if random_metric is not None and (
            y_min - 0.35 * span <= random_metric <= y_max + 0.35 * span
        ):
            y_min = min(y_min, random_metric)
            y_max = max(y_max, random_metric)
            span = max(y_max - y_min, 0.01)
        y_padding = max(span * 0.10, 0.01)
        y_range = [y_min - y_padding, y_max + y_padding]
    else:
        y_range = None

    latest_train_step = train_steps[-1] if train_steps else None
    latest_train_value = train_values[-1] if train_values else None
    latest_train_smoothed = train_smoothed[-1] if train_smoothed else None

    latest_val_step = val_steps[-1] if val_steps else None
    latest_val_value = val_values[-1] if val_values else None
    latest_val_smoothed = val_smoothed[-1] if val_smoothed else None

    if bound_val is not None:
        bound_val_str = f"{bound_val:.4f}"
        if bound_moe is not None:
            bound_val_str += f" ±{bound_moe:.4f}"
    else:
        bound_val_str = "-"

    row_labels = ["● train", "● validation"]
    row_colors = [train_color, val_color]
    smoothed_col = [
        f"{latest_train_smoothed:.4f}" if latest_train_smoothed is not None else "-",
        f"{latest_val_smoothed:.4f}" if latest_val_smoothed is not None else "-",
    ]
    value_col = [
        f"{latest_train_value:.4f}" if latest_train_value is not None else "-",
        f"{latest_val_value:.4f}" if latest_val_value is not None else "-",
    ]
    step_col = [
        f"{latest_train_step}" if latest_train_step is not None else "-",
        f"{latest_val_step}" if latest_val_step is not None else "-",
    ]

    if has_nat_row:
        row_labels.append("◆ test (nat-19)")
        row_colors.append(test_nat_color)
        smoothed_col.append(
            f"{latest_test_nat_smoothed:.4f}"
            if latest_test_nat_smoothed is not None
            else "-"
        )
        value_col.append(f"{latest_test_nat_value:.4f}")
        step_col.append(f"{latest_test_nat_step}")

    row_labels.append("● test (all)" if has_nat_row else "● test")
    row_colors.append(test_color)
    smoothed_col.append(
        f"{latest_test_smoothed:.4f}" if latest_test_smoothed is not None else "-"
    )
    value_col.append(
        f"{latest_test_value:.4f}" if latest_test_value is not None else "-"
    )
    step_col.append(f"{latest_test_step}" if latest_test_step is not None else "-")

    row_labels.append(f"● {bound_label}")
    row_colors.append(bound_color)
    smoothed_col.append("-")
    value_col.append(bound_val_str)
    step_col.append("-")

    if random_metric is not None:
        row_labels.append("● random")
        row_colors.append(random_color)
        smoothed_col.append("-")
        value_col.append(f"{random_metric:.4f}")
        step_col.append("-")

    n_rows = len(row_labels)
    fig.add_trace(
        go.Table(
            columnwidth=[1.70, 1.05, 1.05, 0.85],
            header=dict(
                values=["", "<b>Smoothed</b>", "<b>Value</b>", "<b>Step</b>"],
                fill_color=["white", "#f9fafb", "#f9fafb", "#f9fafb"],
                line_color=["white", "#f3f4f6", "#f3f4f6", "#f3f4f6"],
                line_width=1.5,
                align=["left", "center", "center", "center"],
                font=dict(
                    color="#4b5563",
                    size=14,
                    family="DejaVu Sans, Arial, sans-serif",
                ),
                height=28,
            ),
            cells=dict(
                values=[row_labels, smoothed_col, value_col, step_col],
                fill_color="#ffffff",
                line_color="#f3f4f6",
                line_width=1.5,
                align=["left", "center", "center", "center"],
                font=dict(
                    color=[
                        row_colors,
                        ["#111111"] * n_rows,
                        ["#111111"] * n_rows,
                        ["#111111"] * n_rows,
                    ],
                    size=14,
                    family="DejaVu Sans, Arial, sans-serif",
                ),
                height=26,
            ),
        ),
        row=2,
        col=1,
    )

    display_title = scalar_name.replace("@", "_")
    fig.update_xaxes(
        domain=[0.22, 0.98],
        range=[x_min, x_max],
        showgrid=True,
        gridcolor="#cbd5e1",
        gridwidth=1.8,
        zeroline=False,
        ticks="outside",
        tickwidth=2,
        ticklen=6,
        tickcolor="black",
        tickfont=dict(
            color="black", size=14, family="DejaVu Sans, Arial, sans-serif"
        ),
        row=1,
        col=1,
    )
    fig.update_yaxes(
        range=y_range,
        showgrid=True,
        gridcolor="#cbd5e1",
        gridwidth=1.8,
        zeroline=False,
        ticks="outside",
        tickwidth=2,
        ticklen=6,
        tickcolor="black",
        tickfont=dict(
            color="black", size=14, family="DejaVu Sans, Arial, sans-serif"
        ),
        row=1,
        col=1,
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{display_title}</b>",
            x=0.22,
            y=0.96,
            xanchor="left",
            yref="container",
            font=dict(
                size=22, color="black", family="DejaVu Sans, Arial, sans-serif"
            ),
        ),
        width=640,
        height=fig_height,
        margin=dict(l=24, r=24, t=58, b=16),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    if os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.write_image(output_path, scale=2)

    out_dict: Dict[str, Any] = {
        "latest_train_step": latest_train_step,
        "latest_train_value": latest_train_value,
        "latest_train_smoothed": latest_train_smoothed,
        "latest_val_step": latest_val_step,
        "latest_val_value": latest_val_value,
        "latest_val_smoothed": latest_val_smoothed,
        "latest_test_step": latest_test_step,
        "latest_test_value": latest_test_value,
        "latest_test_smoothed": latest_test_smoothed,
        "latest_test_natural_step": latest_test_nat_step,
        "latest_test_natural_value": latest_test_nat_value,
        "random_metric": random_metric,
    }
    if is_loss:
        out_dict["irreducible_error"] = bound_val
    else:
        out_dict["ceiling"] = bound_val

    json_summary_path = output_path.replace(".png", ".json")
    with open(json_summary_path, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, indent=4)

    if display_in_notebook:
        try:
            from IPython.display import Image, display

            display(Image(filename=output_path))
        except ImportError:
            pass

    return output_path


def plot_all_reranker_curves(
    input_dir: str,
    outdir: Optional[str] = None,
    use_hpo_artifacts: bool = True,
    smoothing_weight: float = 0.6,
    display_in_notebook: bool = True,
) -> Dict[str, str]:
    """
    Reads `best_hyperparameters.json` (or `training_hyperparameters.json`),
    `best_hpo_metrics_history.json` (or `train_metrics_history.json`),
    `test_metrics_history.json`, and `test_diagnostics.json` from `input_dir`,
    and exports PNG + JSON charts.
    """
    hyperparams_path = os.path.join(
        input_dir,
        "best_hyperparameters.json"
        if use_hpo_artifacts
        else "training_hyperparameters.json",
    )
    history_path = os.path.join(
        input_dir,
        "best_hpo_metrics_history.json"
        if use_hpo_artifacts
        else "train_metrics_history.json",
    )
    test_history_path = os.path.join(input_dir, "test_metrics_history.json")
    test_diagnostics_path = os.path.join(input_dir, "test_diagnostics.json")

    if outdir is None:
        outdir = os.path.join(input_dir, "training_metrics_pngs")

    hyperparams_dict = load_hyperparams_dict(hyperparams_path)
    num_candidates = int(hyperparams_dict.get("num_candidates", 20))
    eval_top_k = int(hyperparams_dict.get("eval_top_k", 5))
    focal_gamma = float(hyperparams_dict.get("focal_gamma", 0.0))
    tier_weights = hyperparams_dict.get("tier_weights", (0.28, 0.34, 0.38))

    random_ndcg = calc_random_ndcg(k=eval_top_k, pool_size=num_candidates)
    random_recall = calc_random_recall(k=eval_top_k, pool_size=num_candidates)
    random_precision = calc_random_precision(
        k=eval_top_k, pool_size=num_candidates
    )
    random_mrr = calc_random_mrr(k=eval_top_k, pool_size=num_candidates)
    random_softmax_loss = calc_random_softmax_loss(num_candidates)
    random_focal_loss = calc_random_focal_loss(num_candidates, focal_gamma)
    random_top1_prob = 1.0 / float(num_candidates)

    with open(history_path, "r", encoding="utf-8") as f:
        log_history = json.load(f)

    test_metrics_dict: Optional[Dict[str, Any]] = None
    primary_model: Optional[str] = None
    diagnostics_payload: Optional[Dict[str, Any]] = None

    if os.path.exists(test_history_path):
        with open(test_history_path, "r", encoding="utf-8") as f:
            test_payload = json.load(f)
            test_metrics_dict = test_payload.get("metrics", test_payload)
            primary_model = test_payload.get("primary_model")
            if isinstance(test_payload.get("diagnostics"), dict):
                diagnostics_payload = test_payload["diagnostics"]

    if os.path.exists(test_diagnostics_path):
        with open(test_diagnostics_path, "r", encoding="utf-8") as f:
            diagnostics_payload = json.load(f)

    test_natural_metrics_dict, nat_variant = extract_natural_test_metrics(
        diagnostics_payload=diagnostics_payload,
        primary_variant=primary_model,
        eval_top_k=eval_top_k,
        tier_weights=tier_weights,
    )
    if test_natural_metrics_dict:
        print(
            f"[Plotter] Loaded {len(test_natural_metrics_dict)} Natural Top-19 Test metrics "
            f"(variant={nat_variant}): {sorted(test_natural_metrics_dict.keys())}",
            flush=True,
        )

    metrics = list_reranker_metrics(log_history)
    print(f"metrics: {metrics}", flush=True)

    saved_pngs: Dict[str, str] = {}
    for metric in metrics:
        safe_metric_name = metric.replace("@", "_")
        outfile = os.path.join(outdir, f"{safe_metric_name}.png")

        random_metric: Optional[float] = None
        if "recall" in metric or "hit_rate" in metric:
            random_metric = random_recall
        elif "ndcg" in metric and "delta" not in metric and "synergy" not in metric:
            random_metric = random_ndcg
        elif "mrr" in metric:
            random_metric = random_mrr
        elif "precision" in metric:
            random_metric = random_precision
        elif metric in ("loss_listwise_raw", "loss_llm_aux_raw"):
            random_metric = random_focal_loss
        elif "entropy" in metric:
            random_metric = random_softmax_loss
        elif "top1_prob" in metric:
            random_metric = random_top1_prob

        written = generate_reranker_chart(
            log_history=log_history,
            test_metrics_dict=test_metrics_dict,
            irred_err_dict=None,
            random_metric=random_metric,
            scalar_name=metric,
            output_path=outfile,
            smoothing_weight=smoothing_weight,
            display_in_notebook=display_in_notebook,
            test_natural_metrics_dict=test_natural_metrics_dict,
        )
        if written:
            saved_pngs[metric] = written

    print(f"wrote pngs to {outdir}", flush=True)
    return saved_pngs


def make_plots(use_hpo: bool, input_dir: str):
    outdir = os.path.join(input_dir, "training_metrics_pngs")
    saved = plot_all_reranker_curves(
        input_dir=input_dir,
        outdir=outdir,
        use_hpo_artifacts=use_hpo,
        display_in_notebook=False,
    )
    assert len(saved) > 0
    for png_path in saved.values():
        assert os.path.exists(png_path)
        assert os.path.exists(png_path.replace(".png", ".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="plot training curves flags.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--plot-hpo-files",
        nargs="?",
        const=True,
        default=True,
        required=False,
        type=_str_to_bool,
        help="If true, reads from expected HPO files, else reads from Train files. Default is true.",
    )
    parser.add_argument(
        "--input-dir",
        nargs="?",
        const=True,
        required=False,
        type=str,
        help="the directory holding the output metrics history and hyperparameter files",
    )

    args, _ = parser.parse_known_args()
    use_hpo = True if args.plot_hpo_files is None else args.plot_hpo_files

    input_dir = args.input_dir
    if input_dir is None:
        input_dir = os.path.join(get_output_working_dir(), "full")

    if not os.path.exists(input_dir):
        raise ValueError(f"cannot find input-dir={input_dir}")

    make_plots(use_hpo=use_hpo, input_dir=input_dir)
