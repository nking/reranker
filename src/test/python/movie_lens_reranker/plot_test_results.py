import argparse
import json
import os
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
from plotly.subplots import make_subplots

epilog = textwrap.dedent(r"""
    Example Usages:
      Make sure the reranker conda env is active and cd to the base of the project.

      Write curves for the default input directory:
        python3 src/test/python/movie_lens_reranker/plot_test_results.py \
        --input-dir="./bin/full/" \
        --export-png-dir="./bin/full/"

      Write curves for the Train results and Kaggle input directory w.r.t. reranker dir:
        python3 src/test/python/movie_lens_reranker/plot_test_results.py \
          --input-dir="../full/" \
          --export-png-dir="../full/"

      Write curves for the Train results and a local input directory w.r.t. reranker dir:
        python3 src/test/python/movie_lens_reranker/plot_test_results.py \
          --input-dir="../TMP_RERANKER/TMP03/full" \
          --export-png-dir="../TMP_RERANKER/TMP03/full"
""")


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

# ============================
VARIANT_ORDER = ["stage2_baseline", "fp32", "awq_w4a16", "smoothquant_w8a8"]
VARIANT_LABELS = {
    "stage2_baseline": "Stage-2 Baseline",
    "fp32": "FP32 ONNX",
    "awq_w4a16": "AWQ W4A16",
    "smoothquant_w8a8": "SmoothQuant W8A8",
}
VARIANT_COLORS = {
    "stage2_baseline": "#4B5563",  # slate gray
    "fp32": "#2563EB",             # blue
    "awq_w4a16": "#F59E0B",        # amber
    "smoothquant_w8a8": "#DC2626", # red
}

PNG_EXPORT_WIDTH = 1320


def _style_subplot_titles(fig: go.Figure, font_size: int = 13, yshift: int = 10) -> None:
    """Styles only the subplot-title annotations created by `make_subplots` (never hline annotations)."""
    for ann in fig.layout.annotations or ():
        if ann.y == 1.0 and ann.yref == "paper":
            ann.font = dict(size=font_size, color="#1F2937")
            ann.yshift = yshift


def _apply_header_layout(
    fig: go.Figure,
    title_text: str,
    height: int,
    top_margin: int,
    bottom_margin: int = 75,
    left_margin: int = 72,
    right_margin: int = 44,
    show_legend: bool = True,
    barmode: Optional[str] = "group",
) -> None:
    """
    Applies consistent container-anchored title + horizontal legend positioning so the main title,
    legend, and subplot titles never clip at the top border or overlap each other in HTML or PNG.
    """
    layout_kwargs: Dict[str, Any] = dict(
        title=dict(
            text=f"<b>{title_text}</b>",
            x=0.02,
            xanchor="left",
            y=0.965,
            yanchor="top",
            yref="container",
            font=dict(size=16, color="#0F172A"),
            pad=dict(t=0, b=0),
        ),
        template="plotly_white",
        height=height,
        margin=dict(t=top_margin, b=bottom_margin, l=left_margin, r=right_margin),
    )
    if barmode is not None:
        layout_kwargs["barmode"] = barmode
    if show_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            x=0.02,
            xanchor="left",
            y=0.895,
            yanchor="top",
            yref="container",
            font=dict(size=12, color="#1F2937"),
            bgcolor="rgba(255,255,255,0.85)",
            tracegroupgap=8,
        )
    fig.update_layout(**layout_kwargs)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all_test_artifacts(input_dir: Path) -> Dict[str, Any]:
    """Loads test_metrics_*.json (or test_metrics_history.json), test_diagnostics.json, and test_parity_comparison.json."""
    metrics_by_variant: Dict[str, Dict[str, Any]] = {}

    history = _load_json(input_dir / "test_metrics_history.json")
    if history and isinstance(history.get("comparison"), dict):
        metrics_by_variant.update(history["comparison"])

    for v in ("fp32", "awq_w4a16", "smoothquant_w8a8"):
        per_var = _load_json(input_dir / f"test_metrics_{v}.json")
        if per_var:
            metrics_by_variant[v] = per_var

    diagnostics = _load_json(input_dir / "test_diagnostics.json") or {}
    parity = _load_json(input_dir / "test_parity_comparison.json") or {}
    return {
        "metrics": metrics_by_variant,
        "diagnostics": diagnostics,
        "parity": parity,
    }


def _infer_top_k(metrics_by_variant: Dict[str, Dict[str, Any]]) -> int:
    for entry in metrics_by_variant.values():
        for k in entry.get("metrics", {}).keys():
            if k.startswith(("balanced_ndcg@", "composite_ndcg@", "ndcg@")):
                return int(k.split("@")[1])
    return 5


def build_ranking_and_lift_fig(
    metrics_by_variant: Dict[str, Dict[str, Any]],
    diagnostics: Dict[str, Any],
    top_k: int = 5,
) -> go.Figure:
    """Panel 1: Overall & per-tier ranking metrics vs. Stage-2 Baseline + latency summary."""
    has_balanced = any(
        f"balanced_ndcg@{top_k}" in entry.get("metrics", {})
        for entry in metrics_by_variant.values()
    )
    metric_keys = [
        *([f"balanced_ndcg@{top_k}"] if has_balanced else []),
        f"composite_ndcg@{top_k}",
        f"ndcg@{top_k}",
        f"mrr@{top_k}",
        f"recall@{top_k}",
        "precision@1",
        f"ndcg_head@{top_k}",
        f"ndcg_torso@{top_k}",
        f"ndcg_tail@{top_k}",
    ]
    metric_labels = [
        *([f"Balanced NDCG@{top_k}"] if has_balanced else []),
        f"Comp NDCG@{top_k}",
        f"NDCG@{top_k}",
        f"MRR@{top_k}",
        f"Recall@{top_k}",
        "P@1",
        f"Head NDCG@{top_k}",
        f"Torso NDCG@{top_k}",
        f"Tail NDCG@{top_k}",
    ]

    stage2_base = None
    for ref_var in ("fp32", "awq_w4a16", "smoothquant_w8a8"):
        if ref_var in diagnostics and "stage2_baseline" in diagnostics[ref_var]:
            stage2_base = diagnostics[ref_var]["stage2_baseline"]
            break

    fig = go.Figure()

    if stage2_base:
        y_s2 = [stage2_base.get(k, None) for k in metric_keys]
        fig.add_trace(
            go.Bar(
                name=VARIANT_LABELS["stage2_baseline"],
                x=metric_labels,
                y=y_s2,
                marker_color=VARIANT_COLORS["stage2_baseline"],
                text=[f"{v:.3f}" if v is not None else "" for v in y_s2],
                textposition="outside",
                textfont=dict(size=10),
                cliponaxis=False,
            )
        )

    for v in ("fp32", "awq_w4a16", "smoothquant_w8a8"):
        if v not in metrics_by_variant:
            continue
        entry = metrics_by_variant[v]
        m = entry.get("metrics", {})
        n_ex = entry.get("num_examples", "?")
        ms_q = entry.get("ms_per_example", None)
        ms_tag = f", {ms_q:.1f} ms/q" if isinstance(ms_q, (int, float)) else ""
        y_vals = [m.get(k, None) for k in metric_keys]
        lift = diagnostics.get(v, {}).get("lift_vs_stage2", {})
        hover_texts = [
            (
                f"<b>{VARIANT_LABELS[v]}</b><br>{lbl}: {val:.4f}"
                + (f"<br>Δ vs Stage-2: {lift[k]:+.4f}" if k in lift else "")
            )
            if val is not None
            else ""
            for k, lbl, val in zip(metric_keys, metric_labels, y_vals)
        ]
        fig.add_trace(
            go.Bar(
                name=f"{VARIANT_LABELS[v]} (n={n_ex:,}{ms_tag})"
                if isinstance(n_ex, int)
                else VARIANT_LABELS[v],
                x=metric_labels,
                y=y_vals,
                marker_color=VARIANT_COLORS[v],
                text=[f"{val:.3f}" if val is not None else "" for val in y_vals],
                textposition="outside",
                textfont=dict(size=10),
                cliponaxis=False,
                hovertext=hover_texts,
                hoverinfo="text",
            )
        )

    fig.update_yaxes(title_text="Score", range=[0.0, 1.05])
    _apply_header_layout(
        fig,
        title_text="1. Test Split Ranking Quality vs. Stage-2 Baseline (Full Test Split, All Variants)",
        height=520,
        top_margin=118,
        bottom_margin=65,
    )
    return fig


def build_calibration_fig(diagnostics: Dict[str, Any]) -> go.Figure:
    """
    Panel 2: Calibration before/after temperature scaling T* + confidence vs. accuracy.
    Automatically prefers `calibration_natural_top_m_minus_1` when present so injected
    Stage-2 misses do not pin T* at 5.000, while surfacing full-split calibration in hover text.
    """
    variants = [
        v
        for v in ("fp32", "awq_w4a16", "smoothquant_w8a8")
        if v in diagnostics
        and (
            diagnostics[v].get("calibration_natural_top_m_minus_1")
            or diagnostics[v].get("calibration")
        )
    ]

    use_natural = bool(
        variants
        and all(
            bool(diagnostics[v].get("calibration_natural_top_m_minus_1"))
            for v in variants
        )
    )
    cal_key = "calibration_natural_top_m_minus_1" if use_natural else "calibration"
    scope_tag = (
        "Natural Top-19 Only, Excl. Injected Misses"
        if use_natural
        else "Full Test Split"
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "ECE (10-Bin): Raw vs. Post-Temperature Scaling",
            "Top-1 Accuracy vs. Mean Top-1 Confidence",
        ),
        horizontal_spacing=0.12,
    )
    _style_subplot_titles(fig, font_size=13, yshift=10)

    if not variants:
        return fig

    labels = [
        f"{VARIANT_LABELS[v]}<br>(T*={diagnostics[v][cal_key].get('optimal_temperature', 1.0):.3f})"
        for v in variants
    ]

    raw_ece = [diagnostics[v][cal_key]["ece_10bin"] for v in variants]
    post_ece = [diagnostics[v][cal_key]["post_temp_ece_10bin"] for v in variants]
    acc = [diagnostics[v][cal_key]["top1_accuracy"] for v in variants]
    conf = [diagnostics[v][cal_key]["mean_top1_confidence"] for v in variants]
    raw_nll = [diagnostics[v][cal_key]["nll"] for v in variants]
    post_nll = [diagnostics[v][cal_key]["post_temp_nll"] for v in variants]

    full_hover = [
        (
            f"<br>Full-Split Raw ECE: {diagnostics[v]['calibration']['ece_10bin']:.4f} "
            f"(T*={diagnostics[v]['calibration']['optimal_temperature']:.3f})"
            if use_natural and diagnostics[v].get("calibration")
            else ""
        )
        for v in variants
    ]

    fig.add_trace(
        go.Bar(
            name="Raw ECE",
            x=labels,
            y=raw_ece,
            marker_color="#EF4444",
            text=[f"{v:.4f}" for v in raw_ece],
            textposition="outside",
            cliponaxis=False,
            hovertext=[
                f"<b>{VARIANT_LABELS[v]}</b><br>Raw ECE: {e:.4f}{fh}"
                for v, e, fh in zip(variants, raw_ece, full_hover)
            ],
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Post-T* ECE",
            x=labels,
            y=post_ece,
            marker_color="#10B981",
            text=[f"{v:.4f}" for v in post_ece],
            textposition="outside",
            cliponaxis=False,
            hovertext=[
                f"<b>{VARIANT_LABELS[v]}</b><br>Post-T* ECE: {e:.4f}{fh}"
                for v, e, fh in zip(variants, post_ece, full_hover)
            ],
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            name="Top-1 Accuracy",
            x=labels,
            y=acc,
            marker_color="#2563EB",
            text=[f"{v:.3f}" for v in acc],
            textposition="outside",
            cliponaxis=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="Mean Top-1 Confidence",
            x=labels,
            y=conf,
            marker_color="#93C5FD",
            text=[f"{v:.3f}" for v in conf],
            textposition="outside",
            cliponaxis=False,
            customdata=list(zip(raw_nll, post_nll)),
            hovertemplate=(
                "Confidence: %{y:.4f}<br>"
                "Raw NLL: %{customdata[0]:.4f}<br>"
                "Post-T* NLL: %{customdata[1]:.4f}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    max_ece = max(max(raw_ece, default=0.05), max(post_ece, default=0.05), 0.01)
    fig.update_yaxes(
        title_text="ECE (lower is better)", range=[0, max_ece * 1.25], row=1, col=1
    )
    fig.update_yaxes(title_text="Probability / Accuracy", range=[0, 1.0], row=1, col=2)
    _apply_header_layout(
        fig,
        title_text=f"2. Calibration & Post-Hoc Temperature Scaling (3B — {scope_tag})",
        height=540,
        top_margin=152,
        bottom_margin=72,
    )
    return fig


def build_embedding_ablation_fig(
    diagnostics: Dict[str, Any], top_k: int = 5
) -> Optional[go.Figure]:
    """Panel 3: 3A Counterfactual Embedding Ablation (Baseline vs. Zeroed vs. Shuffled)."""
    ablation = None
    source_variant = None
    for v in ("fp32", "awq_w4a16", "smoothquant_w8a8"):
        if v in diagnostics and "embedding_ablation" in diagnostics[v]:
            ablation = diagnostics[v]["embedding_ablation"]
            source_variant = v
            break
    if not ablation or ablation.get("skipped"):
        return None

    zero = ablation["zeroed_embs"]
    shuf = ablation["shuffled_embs"]
    ndcg_key = f"ablation_ndcg@{top_k}"

    if f"ablation_balanced_ndcg@{top_k}" in zero:
        primary_key = f"ablation_balanced_ndcg@{top_k}"
        primary_label = f"Balanced NDCG@{top_k}"
    elif f"ablation_composite_ndcg@{top_k}" in zero:
        primary_key = f"ablation_composite_ndcg@{top_k}"
        primary_label = f"Composite NDCG@{top_k}"
    else:
        primary_key = None
        primary_label = None

    modes = [
        f"Baseline ({VARIANT_LABELS.get(source_variant, source_variant)})",
        f"Zeroed Embs<br>(Flip={zero['top1_flip_rate']:.1%}, KL={zero['mean_kl_from_baseline']:.2f})",
        f"Shuffled Embs<br>(Flip={shuf['top1_flip_rate']:.1%}, KL={shuf['mean_kl_from_baseline']:.2f})",
    ]
    ndcg_vals = [
        ablation["baseline_ndcg"],
        zero[ndcg_key],
        shuf[ndcg_key],
    ]

    fig = go.Figure()
    if primary_key is not None:
        primary_vals = [
            ablation["baseline_composite_ndcg"],
            zero[primary_key],
            shuf[primary_key],
        ]
        fig.add_trace(
            go.Bar(
                name=primary_label,
                x=modes,
                y=primary_vals,
                marker_color=["#2563EB", "#F59E0B", "#DC2626"],
                text=[f"{v:.4f}" for v in primary_vals],
                textposition="outside",
                cliponaxis=False,
            )
        )
    fig.add_trace(
        go.Bar(
            name=f"Overall NDCG@{top_k}",
            x=modes,
            y=ndcg_vals,
            marker_color=(
                ["#60A5FA", "#FCD34D", "#F87171"]
                if primary_key is not None
                else ["#2563EB", "#F59E0B", "#DC2626"]
            ),
            text=[f"{v:.4f}" for v in ndcg_vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_hline(
        y=0.1474,
        line_dash="dot",
        line_color="#111827",
        annotation_text="Random Baseline (0.1474)",
        annotation_position="top right",
        annotation_bgcolor="rgba(255,255,255,0.85)",
    )
    max_bar = max(
        max(ndcg_vals, default=0.5),
        max(primary_vals, default=0.5) if primary_key is not None else 0.5,
    )
    fig.update_yaxes(title_text="Score", range=[0.0, max(0.65, min(1.08, max_bar * 1.25))])
    _apply_header_layout(
        fig,
        title_text=(
            f"3. Counterfactual Ranker Embedding Ablation "
            f"(3A, n={ablation['num_examples']}, variant={source_variant})"
        ),
        height=500,
        top_margin=118,
        bottom_margin=82,
    )
    return fig


def build_slot_bias_fig(diagnostics: Dict[str, Any]) -> go.Figure:
    """Panel 4: Candidate slot prediction distribution ('A'..'T') + First-Half vs. Second-Half accuracy."""
    variants = [
        v
        for v in ("fp32", "awq_w4a16", "smoothquant_w8a8")
        if v in diagnostics and "causal_slot_bias" in diagnostics[v]
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.66, 0.34],
        subplot_titles=(
            "Predicted Top-1 Rate by Candidate Slot (A–T vs. 5% Uniform)",
            "Causal Recency Check:<br>First-Half (A–J) vs. Second-Half (K–T) Acc",
        ),
        horizontal_spacing=0.10,
    )
    _style_subplot_titles(fig, font_size=13, yshift=10)

    if not variants:
        return fig

    first_rates = diagnostics[variants[0]]["causal_slot_bias"]["slot_pred_rates"]
    slots = list(first_rates.keys())
    uniform_rate = 1.0 / max(1, len(slots))

    for v in variants:
        sb = diagnostics[v]["causal_slot_bias"]
        rates = [sb["slot_pred_rates"].get(s, 0.0) for s in slots]
        fig.add_trace(
            go.Scatter(
                name=f"{VARIANT_LABELS[v]} (H={sb['slot_pred_entropy_ratio']:.4f})",
                x=slots,
                y=rates,
                mode="lines+markers",
                line=dict(color=VARIANT_COLORS[v], width=2.5),
                marker=dict(size=7),
                hovertemplate=f"<b>{VARIANT_LABELS[v]}</b><br>Slot %{{x}}: %{{y:.2%}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    fig.add_hline(
        y=uniform_rate,
        line_dash="dash",
        line_color="#374151",
        annotation_text=f"Uniform ({uniform_rate:.1%})",
        annotation_position="top left",
        annotation_bgcolor="rgba(255,255,255,0.85)",
        row=1,
        col=1,
    )

    v_names = [VARIANT_LABELS[v] for v in variants]
    fh_acc = [diagnostics[v]["causal_slot_bias"]["first_half_top1_acc"] for v in variants]
    sh_acc = [diagnostics[v]["causal_slot_bias"]["second_half_top1_acc"] for v in variants]

    fig.add_trace(
        go.Bar(
            name="First Half (A–J)",
            x=v_names,
            y=fh_acc,
            marker_color="#6366F1",
            text=[f"{a:.3f}" for a in fh_acc],
            textposition="outside",
            cliponaxis=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="Second Half (K–T)",
            x=v_names,
            y=sh_acc,
            marker_color="#0EA5E9",
            text=[f"{a:.3f}" for a in sh_acc],
            textposition="outside",
            cliponaxis=False,
        ),
        row=1,
        col=2,
    )

    max_half = max(max(fh_acc, default=0.5), max(sh_acc, default=0.5))
    fig.update_yaxes(title_text="Prediction Rate", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(
        title_text="Top-1 Accuracy",
        range=[0, max(0.5, min(1.0, max_half * 1.35))],
        row=1,
        col=2,
    )
    _apply_header_layout(
        fig,
        title_text="4. Causal-Mask Positional & Slot Bias Diagnostics (3B)",
        height=560,
        top_margin=170,
        bottom_margin=65,
    )
    return fig


def build_parity_fig(parity: Dict[str, Any], top_k: int = 5) -> Optional[go.Figure]:
    """Panel 5: Quantization & Export Parity Drift (plus Flipped-Query Cost hover info)."""
    comps = parity.get("comparisons", {})
    if not comps:
        return None

    ordered_keys = [
        k
        for k in ("pytorch_vs_fp32", "awq_w4a16_vs_fp32", "smoothquant_w8a8_vs_fp32")
        if k in comps
    ] + [
        k
        for k in comps.keys()
        if k not in ("pytorch_vs_fp32", "awq_w4a16_vs_fp32", "smoothquant_w8a8_vs_fp32")
    ]

    labels = []
    flip_hovers = []
    for k in ordered_keys:
        c = comps[k]
        fc = c.get("flipped_query_cost")
        if fc:
            d_ndcg = fc.get(f"delta_ndcg@{top_k}_on_flipped", 0.0)
            labels.append(
                f"{k}<br>[{c['status']}, n={c['num_shared_examples']:,}]<br>flip ΔNDCG={d_ndcg:+.4f}"
            )
            flip_hovers.append(
                f"<br>Flipped: {fc['n_flipped']}/{fc['n_valid']} ({fc['flip_rate']:.2%})"
                f"<br>ΔNDCG@{top_k} on flipped: {d_ndcg:+.4f}"
                f"<br>ΔP@1 on flipped: {fc.get('delta_p1_on_flipped', 0.0):+.4f}"
                f"<br>FP32 margin (flipped vs agreed): "
                f"{fc.get('mean_fp32_margin_on_flipped', 0.0):.4f} vs {fc.get('mean_fp32_margin_on_agreed', 0.0):.4f}"
            )
        else:
            labels.append(f"{k}<br>[{c['status']}, n={c['num_shared_examples']:,}]")
            flip_hovers.append("")

    top1_agree = [comps[k]["top1_agreement"] for k in ordered_keys]
    topk_key = next(
        (c for c in comps[ordered_keys[0]] if c.startswith("top") and c.endswith("_overlap")),
        f"top{top_k}_overlap",
    )
    topk_overlap = [comps[k].get(topk_key, 0.0) for k in ordered_keys]
    mean_kl = [comps[k]["mean_kl_divergence"] for k in ordered_keys]
    mean_log_diff = [comps[k]["mean_log_prob_abs_diff"] for k in ordered_keys]
    p95_log_diff = [comps[k]["p95_log_prob_abs_diff"] for k in ordered_keys]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Ranking Agreement vs. FP32 Reference",
            "Log-Prob Drift & KL Divergence (Lower Is Better)",
        ),
        horizontal_spacing=0.12,
    )
    _style_subplot_titles(fig, font_size=13, yshift=10)

    fig.add_trace(
        go.Bar(
            name="Top-1 Agreement",
            x=labels,
            y=top1_agree,
            marker_color="#2563EB",
            text=[f"{v:.1%}" for v in top1_agree],
            textposition="outside",
            cliponaxis=False,
            hovertext=[
                f"<b>{k}</b><br>Top-1 Agreement: {v:.2%}{fh}"
                for k, v, fh in zip(ordered_keys, top1_agree, flip_hovers)
            ],
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name=topk_key.replace("_", " ").title(),
            x=labels,
            y=topk_overlap,
            marker_color="#10B981",
            text=[f"{v:.1%}" for v in topk_overlap],
            textposition="outside",
            cliponaxis=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            name="Mean KL Divergence",
            x=labels,
            y=mean_kl,
            marker_color="#8B5CF6",
            text=[f"{v:.4f}" for v in mean_kl],
            textposition="outside",
            cliponaxis=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="Mean |Δ log-prob|",
            x=labels,
            y=mean_log_diff,
            marker_color="#F59E0B",
            text=[f"{v:.4f}" for v in mean_log_diff],
            textposition="outside",
            cliponaxis=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="P95 |Δ log-prob|",
            x=labels,
            y=p95_log_diff,
            marker_color="#DC2626",
            text=[f"{v:.3f}" for v in p95_log_diff],
            textposition="outside",
            cliponaxis=False,
        ),
        row=1,
        col=2,
    )

    max_drift = max(
        max(mean_kl, default=0.1),
        max(mean_log_diff, default=0.1),
        max(p95_log_diff, default=0.1),
        0.05,
    )
    fig.update_xaxes(tickangle=0)
    fig.update_yaxes(title_text="Agreement Rate", range=[0, 1.16], tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="Divergence / Abs Diff", range=[0, max_drift * 1.24], row=1, col=2)
    _apply_header_layout(
        fig,
        title_text="5. Export & Quantization Parity Drift (test_parity_comparison.json)",
        height=560,
        top_margin=152,
        bottom_margin=95,
    )
    return fig


def build_permutation_and_reordering_fig(
    diagnostics: Dict[str, Any], top_k: int = 5
) -> Optional[go.Figure]:
    """
    Panel 6: 3C Candidate Permutation Consistency (left) +
    Query-Level Stage-2 Reordering Dynamics & Bootstrap 95% CI on Natural Top-19 (right).
    """
    perm_diag = None
    perm_var = None
    for v in ("fp32", "awq_w4a16", "smoothquant_w8a8"):
        pc = diagnostics.get(v, {}).get("permutation_consistency")
        if pc and not pc.get("skipped"):
            perm_diag = pc
            perm_var = v
            break

    reord_variants = [
        v
        for v in ("fp32", "awq_w4a16", "smoothquant_w8a8")
        if diagnostics.get(v, {}).get("reordering_vs_stage2", {}).get("natural_top_m_minus_1")
    ]

    if perm_diag is None and not reord_variants:
        return None

    perm_sub = (
        f"3C Permutation Consistency ({VARIANT_LABELS.get(perm_var, perm_var)})<br>"
        f"n={perm_diag['num_examples']}, Mean KL={perm_diag['mean_kl_divergence']:.4f}"
        if perm_diag
        else "3C Permutation Consistency (N/A)"
    )

    reord_sub = "Query Reordering vs. Stage-2 (Natural Top-19)"
    if reord_variants:
        ref_v = reord_variants[0]
        boot_nat = (
            diagnostics[ref_v]
            .get("bootstrap_ci_vs_stage2", {})
            .get("natural_top_m_minus_1", {})
            .get(f"delta_ndcg@{top_k}")
        )
        if boot_nat:
            reord_sub = (
                f"Query Reordering vs. Stage-2 (Natural Top-19)<br>"
                f"{VARIANT_LABELS[ref_v]} ΔNDCG@{top_k}={boot_nat['mean_delta']:+.4f}, "
                f"95% CI [{boot_nat['ci95_lo']:+.4f}, {boot_nat['ci95_hi']:+.4f}]"
            )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(perm_sub, reord_sub),
        horizontal_spacing=0.12,
    )
    _style_subplot_titles(fig, font_size=13, yshift=10)

    if perm_diag is not None:
        p_metrics = [
            ("Kendall τ", perm_diag["mean_kendall_tau"], "#2563EB"),
            ("Spearman ρ", perm_diag["mean_spearman_rho"], "#3B82F6"),
            ("Top-1 Agree", perm_diag["top1_agreement"], "#10B981"),
            (f"Top-{top_k} Overlap", perm_diag.get(f"top{top_k}_overlap", 0.0), "#059669"),
            (f"Top-{top_k} Jaccard", perm_diag.get(f"top{top_k}_jaccard", 0.0), "#6366F1"),
        ]
        fig.add_trace(
            go.Bar(
                name="Permutation Consistency",
                x=[m[0] for m in p_metrics],
                y=[m[1] for m in p_metrics],
                marker_color=[m[2] for m in p_metrics],
                text=[f"{m[1]:.3f}" for m in p_metrics],
                textposition="outside",
                cliponaxis=False,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    if reord_variants:
        r_keys = [
            ("Win Rate", "win_rate"),
            ("Tie Rate", "tie_rate"),
            ("Loss Rate", "loss_rate"),
            (f"Top-{top_k} Promo", f"top{top_k}_promo_rate"),
            (f"Top-{top_k} Demo", f"top{top_k}_demo_rate"),
            ("S2 Spearman ρ", "s2_spearman_rho"),
        ]
        for v in reord_variants:
            rn = diagnostics[v]["reordering_vs_stage2"]["natural_top_m_minus_1"]
            vals = [rn.get(k, 0.0) for _, k in r_keys]
            fig.add_trace(
                go.Bar(
                    name=f"{VARIANT_LABELS[v]} (NetWin={rn.get('net_win_rate', 0.0):+.3f})",
                    x=[lbl for lbl, _ in r_keys],
                    y=vals,
                    marker_color=VARIANT_COLORS[v],
                    text=[f"{val:.3f}" for val in vals],
                    textposition="outside",
                    textfont=dict(size=10),
                    cliponaxis=False,
                ),
                row=1,
                col=2,
            )

    fig.update_yaxes(title_text="Consistency (1.0 = Invariant)", range=[0, 1.15], row=1, col=1)
    fig.update_yaxes(title_text="Rate / Correlation", range=[0, 1.15], row=1, col=2)
    _apply_header_layout(
        fig,
        title_text="6. Order Invariance (3C) & Query-Level Reordering Dynamics vs. Stage-2",
        height=565,
        top_margin=172,
        bottom_margin=70,
    )
    return fig


def build_history_and_diversity_fig(
    diagnostics: Dict[str, Any], top_k: int = 5
) -> Optional[go.Figure]:
    """
    Panel 7: Natural Top-19 Lift by Watch-History Length (left) +
    Catalog & Slate Diversity Guardrails vs. Stage-2 (right).
    """
    hist_variants = [
        v
        for v in ("fp32", "awq_w4a16", "smoothquant_w8a8")
        if diagnostics.get(v, {}).get("history_length_breakdown")
    ]
    div_variants = [
        v
        for v in ("fp32", "awq_w4a16", "smoothquant_w8a8")
        if diagnostics.get(v, {}).get("catalog_and_diversity")
    ]

    if not hist_variants and not div_variants:
        return None

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Natural Top-19 NDCG@{top_k} by Watch-History Length",
            f"Catalog & Slate Diversity Guardrails (Top-{top_k} vs. Stage-2)",
        ),
        horizontal_spacing=0.12,
    )
    _style_subplot_titles(fig, font_size=13, yshift=10)

    max_hist_val = 0.5
    if hist_variants:
        ref_h = diagnostics[hist_variants[0]]["history_length_breakdown"]
        buckets = [b for b, s in ref_h.items() if s.get("n", 0) > 0]
        bucket_labels = [f"{b}<br>(n={ref_h[b]['n']:,})" for b in buckets]

        s2_vals = [ref_h[b].get(f"s2_ndcg@{top_k}", 0.0) for b in buckets]
        max_hist_val = max(max_hist_val, max(s2_vals, default=0.0))
        fig.add_trace(
            go.Bar(
                name=VARIANT_LABELS["stage2_baseline"],
                x=bucket_labels,
                y=s2_vals,
                marker_color=VARIANT_COLORS["stage2_baseline"],
                text=[f"{val:.3f}" for val in s2_vals],
                textposition="outside",
                cliponaxis=False,
            ),
            row=1,
            col=1,
        )
        for v in hist_variants:
            hb = diagnostics[v]["history_length_breakdown"]
            rr_vals = [hb.get(b, {}).get(f"rr_ndcg@{top_k}", 0.0) for b in buckets]
            deltas = [hb.get(b, {}).get(f"delta_ndcg@{top_k}", 0.0) for b in buckets]
            max_hist_val = max(max_hist_val, max(rr_vals, default=0.0))
            fig.add_trace(
                go.Bar(
                    name=VARIANT_LABELS[v],
                    x=bucket_labels,
                    y=rr_vals,
                    marker_color=VARIANT_COLORS[v],
                    text=[f"{val:.3f}<br>({d:+.3f})" for val, d in zip(rr_vals, deltas)],
                    textposition="outside",
                    cliponaxis=False,
                ),
                row=1,
                col=1,
            )

    if div_variants:
        ref_d = diagnostics[div_variants[0]]["catalog_and_diversity"]
        d_specs = []
        if f"rr_catalog_coverage@{top_k}" in ref_d:
            d_specs.append(("Coverage", f"s2_catalog_coverage@{top_k}", f"rr_catalog_coverage@{top_k}"))
        if f"rr_gini@{top_k}" in ref_d:
            d_specs.append(("Gini (↓ better)", f"s2_gini@{top_k}", f"rr_gini@{top_k}"))
        if f"rr_ild@{top_k}" in ref_d:
            d_specs.append(("ILD (Cosine Dist)", f"s2_ild@{top_k}", f"rr_ild@{top_k}"))

        if d_specs:
            d_labels = [s[0] for s in d_specs]
            if any(s[1] in ref_d for s in d_specs):
                s2_d = [ref_d.get(s[1], 0.0) for s in d_specs]
                fig.add_trace(
                    go.Bar(
                        name=VARIANT_LABELS["stage2_baseline"],
                        x=d_labels,
                        y=s2_d,
                        marker_color=VARIANT_COLORS["stage2_baseline"],
                        text=[f"{val:.3f}" for val in s2_d],
                        textposition="outside",
                        textfont=dict(size=10),
                        cliponaxis=False,
                        showlegend=not bool(hist_variants),
                    ),
                    row=1,
                    col=2,
                )
            for v in div_variants:
                dv = diagnostics[v]["catalog_and_diversity"]
                rr_d = [dv.get(s[2], 0.0) for s in d_specs]
                nov_note = (
                    f"<br>Novelty@{top_k}: {dv[f'rr_novelty@{top_k}']:.2f} "
                    f"(S2: {dv.get(f's2_novelty@{top_k}', 0.0):.2f})"
                    if f"rr_novelty@{top_k}" in dv
                    else ""
                )
                fig.add_trace(
                    go.Bar(
                        name=VARIANT_LABELS[v],
                        x=d_labels,
                        y=rr_d,
                        marker_color=VARIANT_COLORS[v],
                        text=[f"{val:.3f}" for val in rr_d],
                        textposition="outside",
                        textfont=dict(size=10),
                        cliponaxis=False,
                        hovertext=[
                            f"<b>{VARIANT_LABELS[v]}</b><br>{lbl}: {val:.4f}{nov_note}"
                            for lbl, val in zip(d_labels, rr_d)
                        ],
                        hoverinfo="text",
                        showlegend=not bool(hist_variants),
                    ),
                    row=1,
                    col=2,
                )

    fig.update_yaxes(
        title_text=f"NDCG@{top_k}",
        range=[0, min(1.08, max(0.75, max_hist_val * 1.28))],
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Metric Value", range=[0, 1.14], row=1, col=2)
    _apply_header_layout(
        fig,
        title_text="7. Watch-History Stratification & Catalog / Slate Diversity Guardrails",
        height=545,
        top_margin=152,
        bottom_margin=72,
    )
    return fig


def save_combined_html(figures: List[go.Figure], out_html: Path, title: str) -> None:
    """Combines all Plotly figures into one self-contained interactive HTML dashboard."""
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>{title}</title>",
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:1360px;margin:0 auto;padding:24px;background:#f8fafc;color:#0f172a;}"
        ".card{background:#fff;border-radius:10px;box-shadow:0 1px 4px rgba(0,0,0,0.08);padding:16px;margin-bottom:24px;}"
        "h1{margin-top:0;font-size:24px;}"
        "</style></head><body>",
        f"<h1>{title}</h1>",
    ]
    for idx, fig in enumerate(figures):
        include_js = "cdn" if idx == 0 else False
        html_div = fig.to_html(full_html=False, include_plotlyjs=include_js)
        parts.append(f"<div class='card'>{html_div}</div>")
    parts.append("</body></html>")

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text("\n".join(parts), encoding="utf-8")
    print(f"[Plotter] Saved interactive dashboard -> {out_html}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot reranker test metrics, 3A/3B/3C diagnostics, and quantization parity JSONs with Plotly.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing test_metrics_*.json, test_diagnostics.json, and test_parity_comparison.json",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=None,
        help="Path for combined HTML report (default: <input-dir>/test_results_dashboard.html)",
    )
    parser.add_argument(
        "--export-png-dir",
        type=Path,
        default=None,
        help="Optional directory to also export individual PNGs (requires kaleido)",
    )
    args = parser.parse_args()

    data = load_all_test_artifacts(args.input_dir)
    top_k = _infer_top_k(data["metrics"])

    named_figs = [
        ("01_ranking_and_stage2_lift", build_ranking_and_lift_fig(data["metrics"], data["diagnostics"], top_k=top_k)),
        ("02_calibration_temp_scaling", build_calibration_fig(data["diagnostics"])),
        ("03_embedding_ablation", build_embedding_ablation_fig(data["diagnostics"], top_k=top_k)),
        ("04_causal_slot_bias", build_slot_bias_fig(data["diagnostics"])),
        ("05_quantization_parity", build_parity_fig(data["parity"], top_k=top_k)),
        ("06_permutation_and_reordering", build_permutation_and_reordering_fig(data["diagnostics"], top_k=top_k)),
        ("07_history_lift_and_diversity", build_history_and_diversity_fig(data["diagnostics"], top_k=top_k)),
    ]
    valid_figs = [(name, fig) for name, fig in named_figs if fig is not None]

    out_html = args.output_html or (args.input_dir / "test_results_dashboard.html")
    save_combined_html(
        [fig for _, fig in valid_figs],
        out_html=out_html,
        title="Qwen2.5-0.5B Movie Reranker — Test Metrics, Diagnostics & Parity Report",
    )

    if args.export_png_dir is not None:
        args.export_png_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in valid_figs:
            png_path = args.export_png_dir / f"{name}.png"
            export_h = int(fig.layout.height or 550)
            fig.write_image(str(png_path), width=PNG_EXPORT_WIDTH, height=export_h, scale=2)
            print(f"[Plotter] Exported PNG -> {png_path} ({PNG_EXPORT_WIDTH}x{export_h})")
