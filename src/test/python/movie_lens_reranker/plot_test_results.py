import json
import os
import sys
from pathlib import Path
from typing import Any, List

import plotly.graph_objects as go
from plotly.subplots import make_subplots

def _get_project_dir() -> str:
    cwd = os.getcwd()
    head = cwd
    proj_dir = ""
    while head and head != os.sep:
        head, tail = os.path.split(head)
        if tail:  # Add only if not an empty string (e.g., from root or multiple separators)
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

from helper import *

#============================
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
            if k.startswith("composite_ndcg@"):
                return int(k.split("@")[1])
    return 5


def build_ranking_and_lift_fig(
    metrics_by_variant: Dict[str, Dict[str, Any]],
    diagnostics: Dict[str, Any],
    top_k: int = 5,
) -> go.Figure:
    """Panel 1: Overall & per-tier ranking metrics vs. Stage-2 Baseline + latency summary."""
    metric_keys = [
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
        f"Comp NDCG@{top_k}",
        f"NDCG@{top_k}",
        f"MRR@{top_k}",
        f"Recall@{top_k}",
        "P@1",
        f"Head NDCG@{top_k}",
        f"Torso NDCG@{top_k}",
        f"Tail NDCG@{top_k}",
    ]

    # Prefer full-split Stage-2 baseline (from fp32 or awq_w4a16)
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
                + (
                    f"<br>Δ vs Stage-2: {lift[k]:+.4f}"
                    if k in lift
                    else ""
                )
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
                hovertext=hover_texts,
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title="1. Test Split Ranking Quality vs. Stage-2 Baseline (All Variants)",
        barmode="group",
        yaxis=dict(title="Score", range=[0.0, 1.08]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        template="plotly_white",
        height=460,
        margin=dict(t=90, b=50),
    )
    return fig


def build_calibration_fig(diagnostics: Dict[str, Any]) -> go.Figure:
    """Panel 2: Calibration before/after temperature scaling T* + confidence vs. accuracy."""
    variants = [
        v
        for v in ("fp32", "awq_w4a16", "smoothquant_w8a8")
        if v in diagnostics and "calibration" in diagnostics[v]
    ]
    labels = [
        f"{VARIANT_LABELS[v]}<br>(T*={diagnostics[v]['calibration'].get('optimal_temperature', 1.0):.3f})"
        for v in variants
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "ECE (10-Bin): Raw vs. Post-Temperature Scaling",
            "Top-1 Accuracy vs. Mean Top-1 Confidence & NLL",
        ),
        horizontal_spacing=0.14,
    )

    if not variants:
        return fig

    raw_ece = [diagnostics[v]["calibration"]["ece_10bin"] for v in variants]
    post_ece = [diagnostics[v]["calibration"]["post_temp_ece_10bin"] for v in variants]
    acc = [diagnostics[v]["calibration"]["top1_accuracy"] for v in variants]
    conf = [diagnostics[v]["calibration"]["mean_top1_confidence"] for v in variants]
    raw_nll = [diagnostics[v]["calibration"]["nll"] for v in variants]
    post_nll = [diagnostics[v]["calibration"]["post_temp_nll"] for v in variants]

    fig.add_trace(
        go.Bar(
            name="Raw ECE",
            x=labels,
            y=raw_ece,
            marker_color="#EF4444",
            text=[f"{v:.4f}" for v in raw_ece],
            textposition="outside",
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

    fig.update_yaxes(title_text="ECE (lower is better)", range=[0, max(raw_ece) * 1.25], row=1, col=1)
    fig.update_yaxes(title_text="Probability / Accuracy", range=[0, 1.0], row=1, col=2)
    fig.update_layout(
        title="2. Calibration & Post-Hoc Temperature Scaling Diagnostics (3B)",
        barmode="group",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0.0),
        margin=dict(t=100, b=50),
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
    comp_key = f"ablation_composite_ndcg@{top_k}"
    ndcg_key = f"ablation_ndcg@{top_k}"

    modes = [
        f"Baseline ({VARIANT_LABELS.get(source_variant, source_variant)})",
        f"Zeroed Embs<br>(Flip={zero['top1_flip_rate']:.1%}, KL={zero['mean_kl_from_baseline']:.2f})",
        f"Shuffled Embs<br>(Flip={shuf['top1_flip_rate']:.1%}, KL={shuf['mean_kl_from_baseline']:.2f})",
    ]
    comp_vals = [
        ablation["baseline_composite_ndcg"],
        zero[comp_key],
        shuf[comp_key],
    ]
    ndcg_vals = [
        ablation["baseline_ndcg"],
        zero[ndcg_key],
        shuf[ndcg_key],
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=f"Composite NDCG@{top_k}",
            x=modes,
            y=comp_vals,
            marker_color=["#2563EB", "#F59E0B", "#DC2626"],
            text=[f"{v:.4f}" for v in comp_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"Overall NDCG@{top_k}",
            x=modes,
            y=ndcg_vals,
            marker_color=["#60A5FA", "#FCD34D", "#F87171"],
            text=[f"{v:.4f}" for v in ndcg_vals],
            textposition="outside",
        )
    )
    fig.add_hline(
        y=0.1474,
        line_dash="dot",
        line_color="#111827",
        annotation_text="Random Baseline (0.1474)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=(
            f"3. Counterfactual Ranker Embedding Ablation (3A, n={ablation['num_examples']}, "
            f"variant={source_variant})"
        ),
        barmode="group",
        yaxis=dict(title="Score", range=[0.0, 1.05]),
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
        margin=dict(t=85, b=60),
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
        column_widths=[0.68, 0.32],
        subplot_titles=(
            "Predicted Top-1 Rate by Candidate Slot (A–T vs. 5% Uniform)",
            "Causal Recency Check: First-Half (A–J) vs. Second-Half (K–T) Acc",
        ),
        horizontal_spacing=0.10,
    )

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
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(title_text="Prediction Rate", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="Top-1 Accuracy", range=[0, 0.95], row=1, col=2)
    fig.update_layout(
        title="4. Causal-Mask Positional & Slot Bias Diagnostics (3B)",
        barmode="group",
        template="plotly_white",
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0.0),
        margin=dict(t=105, b=50),
    )
    return fig


def build_parity_fig(parity: Dict[str, Any]) -> Optional[go.Figure]:
    """Panel 5: Quantization & Export Parity Drift from test_parity_comparison.json."""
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

    labels = [
        f"{k}<br>[{comps[k]['status']}, n={comps[k]['num_shared_examples']:,}]"
        for k in ordered_keys
    ]
    top1_agree = [comps[k]["top1_agreement"] for k in ordered_keys]
    topk_key = next((c for c in comps[ordered_keys[0]] if c.startswith("top") and c.endswith("_overlap")), "top5_overlap")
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
        horizontal_spacing=0.14,
    )

    fig.add_trace(
        go.Bar(
            name="Top-1 Agreement",
            x=labels,
            y=top1_agree,
            marker_color="#2563EB",
            text=[f"{v:.1%}" for v in top1_agree],
            textposition="outside",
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
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(title_text="Agreement Rate", range=[0, 1.15], tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="Divergence / Abs Diff", row=1, col=2)
    fig.update_layout(
        title="5. Export & Quantization Parity Drift (test_parity_comparison.json)",
        barmode="group",
        template="plotly_white",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0.0),
        margin=dict(t=105, b=50),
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
    import argparse
    import textwrap
    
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
    parser = argparse.ArgumentParser(
        description="Plot reranker test metrics, 3A/3B diagnostics, and quantization parity JSONs with Plotly."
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
        ("05_quantization_parity", build_parity_fig(data["parity"])),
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
            fig.write_image(str(png_path), width=1280, height=520, scale=2)
            print(f"[Plotter] Exported PNG -> {png_path}")