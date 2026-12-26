"""Pro-quant step 2: Compute-free interactive WebGL/Plotly tearsheet builder.

Reads already-saved run JSON/CSV files (ZERO backtest recomputation during plotting!)
and writes a smooth 60fps dark HTML report using Plotly WebGL.

Usage:
    python quant_lab/tearsheet.py output/mt5_full_universe_10_16y.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


def build_tearsheet(json_path: Path, out_html: Path) -> None:
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = rows.get("rows") or rows.get("results") or []
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No rows found in {json_path}")

    # Filter cleanly for scatter: IS R vs OOS R (top-right quadrant = real consistency!)
    df_p = df[df["n"] >= 20].copy() if "n" in df.columns else df.copy()
    x_col = "is_r" if "is_r" in df_p.columns else df_p.columns[0]
    y_col = "oos_r" if "oos_r" in df_p.columns else "tot_r"
    color_col = "fit5k" if "fit5k" in df_p.columns else None

    fig_sc = go.Figure()
    palette = {"OK": "#3fb950", "TIGHT": "#d29922", "BLOCKED": "#f85149"}
    if color_col:
        for grp, g in df_p.groupby(color_col):
            fig_sc.add_trace(go.Scattergl(
                x=g[x_col], y=g[y_col], mode="markers", name=f"$5k: {grp}",
                marker=dict(size=9, color=palette.get(grp, "#58a6ff"), opacity=0.85, line=dict(width=0.6, color="#0d1117")),
                text=[f"{r['symbol']} {r.get('tf','D1')} · {r['strategy']}<br>n={r['n']} tot={r.get('tot_r',0):+.1f}R PF={r.get('pf',0):.2f} p={r.get('p_boot',1):.3f}" for _, r in g.iterrows()],
                hovertemplate="%{text}<br>IS=%{x:+.1f}R | OOS=%{y:+.1f}R<extra></extra>",
            ))
    else:
        fig_sc.add_trace(go.Scattergl(x=df_p[x_col], y=df_p[y_col], mode="markers", marker=dict(color="#58a6ff", size=9)))
    fig_sc.add_hline(y=0, line=dict(color="#8b949e", dash="dot"))
    fig_sc.add_vline(x=0, line=dict(color="#8b949e", dash="dot"))
    fig_sc.update_layout(
        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
        title=f"IS vs OOS Consistency Map ({len(df_p)} cells from {json_path.name})",
        xaxis_title=f"{x_col} (R)", yaxis_title=f"{y_col} (R)",
        height=480, margin=dict(l=55, r=20, t=55, b=45),
    )

    top = df_p.sort_values(y_col, ascending=False).head(20)
    lbls = [f"{r['symbol']} {r.get('tf','D1')} {r['strategy']}" for _, r in top.iterrows()]
    fig_bar = go.Figure(go.Bar(
        x=top[y_col], y=lbls, orientation="h",
        marker=dict(color=["#3fb950" if v > 0 else "#f85149" for v in top[y_col]]),
        hovertemplate="%{y}<br>OOS R: %{x:+.1f}R<extra></extra>",
    ))
    fig_bar.update_layout(
        template="plotly_dark", paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
        title="Top 20 by OOS R", xaxis_title="OOS R",
        yaxis=dict(autorange="reversed"),
        height=540, margin=dict(l=240, r=20, t=50, b=40),
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Azalyst Alpha X Tearsheet — {json_path.stem}</title>
<style>body{{margin:0;background:#0d1117;color:#e6edf3;font-family:-apple-system,Segoe UI,sans-serif;padding:18px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:10px;margin-bottom:16px}}</style>
</head><body>
<h2 style="margin:0 0 12px">Azalyst Alpha X — Quant Tearsheet ({json_path.name})</h2>
<div class="card">{fig_sc.to_html(full_html=False, include_plotlyjs='cdn')}</div>
<div class="card">{fig_bar.to_html(full_html=False, include_plotlyjs=False)}</div>
</body></html>"""
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote tearsheet -> {out_html} ({out_html.stat().st_size/1024:.0f} KB)")


def main():
    ap = argparse.ArgumentParser(description="Build interactive dark Plotly tearsheet from saved JSON results")
    ap.add_argument("input_json", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (args.input_json.parent / "quant_plots" / f"{args.input_json.stem}_tearsheet.html")
    build_tearsheet(args.input_json, out)


if __name__ == "__main__":
    main()
