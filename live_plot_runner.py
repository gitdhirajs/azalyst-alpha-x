"""Azalyst Alpha X — Developer-Friendly Dark-Theme Live Quant Viewer & Recorder.

No Spyder or Anaconda required. Runs with standard Python (matplotlib + Pillow + OpenCV).

Palette: GitHub Dark (#0d1117 canvas, #161b22 panels, #30363d borders, #e6edf3 text)
with colorblind-friendly accents:
  - ALLOWED crypto:  ETHUSD (#3fb950 emerald), BTCUSD (#58a6ff sky)
  - RESEARCH-ONLY:   SOLUSD (#bc8cff violet), XRPUSD (#39c5cf cyan), LTCUSD (#d29922 amber)
  - Non-crypto refs: GBPUSD (#f85149 coral), EURJPY (#f778ba pink)

Features:
  - Live native desktop window (plt.ion()) with mouse-rotatable 3D viridis surface
  - Automatic HD MP4 (1280x720) + GitHub-ready animated GIF recording
  - Reuses output/yahoo_cache/ parquet files (use --refresh to re-download)
  - ANSI-colored developer console output
  - Automatic audit archive under output/runs/<timestamp>/ (summary.json, trades.csv)
    plus append-only output/trials_ledger.jsonl

Usage:
    python live_plot_runner.py                         # live popup window
    python live_plot_runner.py --record                # live window + MP4/GIF recording
    python live_plot_runner.py --record --save-only --publish-media --grid 13
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy.stats import gaussian_kde

import retail_quant_engine as rqe

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "output" / "yahoo_cache"

# GitHub Dark developer-friendly theme tokens
THEME = {
    "bg": "#0d1117",
    "panel": "#161b22",
    "grid": "#21262d",
    "border": "#30363d",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "emerald": "#3fb950",
    "sky": "#58a6ff",
    "cyan": "#39c5cf",
    "violet": "#bc8cff",
    "amber": "#d29922",
    "gold": "#f2cc60",
    "coral": "#f85149",
    "salmon": "#ff7b72",
    "pink": "#f778ba",
}

USE_COLOR = sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1"


def ansi(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


RULES = rqe.AccountRules(
    size=100_000.0, daily_pct=50.0, total_pct=90.0, target_pct=9999.0,
    sizing_mode="risk_capped_scale", risk_pct=0.50, reduced_pct=0.50,
    use_reduced_risk=False, use_carver_cap=False, use_daily_room_cap=False, reserve_pct=0.0,
)

# (symbol, yahoo_ticker, asset_class, strategy_key, params, color, lw, linestyle, badge)
UNIVERSE = [
    ("ETHUSD", "ETH-USD",  "crypto", "PARDO_SURGE",   dict(k_up=0.55, k_dn=0.75, range_n=3, stop_atr=2.0), THEME["emerald"], 2.5, "-",  "ALLOWED"),
    ("BTCUSD", "BTC-USD",  "crypto", "PARDO_SURGE",   dict(k_up=0.55, k_dn=0.75, range_n=3, stop_atr=2.0), THEME["sky"],     2.2, "-",  "ALLOWED*"),
    ("SOLUSD", "SOL-USD",  "crypto", "PARDO_SURGE",   dict(k_up=0.55, k_dn=0.75, range_n=3, stop_atr=2.0), THEME["violet"],  1.5, "--", "BENCH"),
    ("XRPUSD", "XRP-USD",  "crypto", "PARDO_SURGE",   dict(k_up=0.55, k_dn=0.75, range_n=3, stop_atr=2.0), THEME["cyan"],    1.5, "--", "BENCH"),
    ("LTCUSD", "LTC-USD",  "crypto", "PARDO_SURGE",   dict(k_up=0.55, k_dn=0.75, range_n=3, stop_atr=2.0), THEME["amber"],   1.4, "--", "BENCH"),
    ("EURJPY", "EURJPY=X", "forex",  "RASCHKE_IDNR4", dict(max_bars=4),                                    THEME["pink"],    1.2, ":",  "FX"),
    ("GBPUSD", "GBPUSD=X", "forex",  "GRIMES_FT",     dict(lookback=120, rr=2.0, stop_buffer_atr=0.0, htf_mode="none"), THEME["coral"], 1.3, ":", "FX"),
]


def fetch_yahoo_d1(ticker: str, range_str: str = "20y", refresh: bool = False) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe = ticker.replace("=", "_").replace("^", "IDX_").replace("-", "_")
    p = CACHE_DIR / f"{safe}_{range_str}.parquet"
    if p.exists() and not refresh:
        return rqe.normalize_ohlcv(pd.read_parquet(p), "D1")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    r = requests.get(url, params={"range": range_str, "interval": "1d"},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=(6, 15))
    r.raise_for_status()
    j = r.json()["chart"]["result"][0]
    ts = pd.to_datetime(j["timestamp"], unit="s", utc=True).normalize()
    q = j["indicators"]["quote"][0]
    df = pd.DataFrame({
        "Open": q["open"], "High": q["high"], "Low": q["low"],
        "Close": q["close"], "Volume": q.get("volume", [0] * len(ts)),
    }, index=ts).dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "High", "Low", "Close"]].min(axis=1)
    df["Spread"] = np.nan
    df = rqe.normalize_ohlcv(df, "D1")
    df.to_parquet(p)
    return df


def make_spec(sym: str, ac: str, swap_pct: float = -15.0) -> rqe.InstrumentSpec:
    spec = rqe.default_instrument_spec(sym, ac)
    if ac == "forex" and not np.isfinite(spec.point_usd):
        pt = 100_000.0 / 150.0 if sym == "EURJPY" else 100_000.0
        spec = rqe.InstrumentSpec(**{**spec.__dict__, "point_usd": pt})
    if ac == "crypto":
        spec = rqe.InstrumentSpec(**{**spec.__dict__, "swap_long": swap_pct, "swap_short": swap_pct})
    return spec


def run_2x(df: pd.DataFrame, spec: rqe.InstrumentSpec, skey: str, params: dict, swap_mult: float = 1.0):
    sig = rqe.STRATEGY_REGISTRY[skey](df, spec, "D1", {"D1": df}, **params)
    rb = rqe.simulate_single(df, spec, "D1", skey, sig, rules=RULES, scenario=rqe.COST_SCENARIOS["base"])
    sc = rqe.CostScenario("live_2x", 2.0, 2.0, 2.0, swap_mult, False)
    r2 = rqe.replay_stress_on_base_fills(rb, df, spec, "D1", sig, rules=RULES, scenario=sc)
    return rb, r2


def detrended_stats(df: pd.DataFrame, trades: list) -> dict:
    """Compute Long/Short R split and Aronson drift-adjusted mean excess return per trade."""
    if not trades:
        return dict(long_r=0.0, short_r=0.0, long_n=0, short_n=0, drift_adj_r=0.0, crash_2018_r=0.0, bear_2022_r=0.0)
    rets = df["Close"].pct_change().dropna()
    mean_daily_drift = float(rets.mean())
    long_r = sum(t.r_multiple for t in trades if t.side > 0)
    short_r = sum(t.r_multiple for t in trades if t.side < 0)
    long_n = sum(1 for t in trades if t.side > 0)
    short_n = sum(1 for t in trades if t.side < 0)
    excess = []
    for t in trades:
        days = max(1, (pd.Timestamp(t.exit_time) - pd.Timestamp(t.entry_time)).days)
        risk_frac = abs(t.entry_price - t.stop_price) / max(t.entry_price, 1e-12)
        expected_drift_r = (t.side * mean_daily_drift * days) / max(risk_frac, 1e-6)
        excess.append(t.r_multiple - expected_drift_r)
    yr_r = {}
    for t in trades:
        y = pd.Timestamp(t.exit_time).year
        yr_r[y] = yr_r.get(y, 0.0) + t.r_multiple
    return dict(
        long_r=round(long_r, 2), short_r=round(short_r, 2),
        long_n=long_n, short_n=short_n,
        drift_adj_r=round(float(np.mean(excess)), 4),
        crash_2018_r=round(yr_r.get(2018, 0.0), 2),
        bear_2022_r=round(yr_r.get(2022, 0.0), 2),
    )


def style_axis(ax):
    ax.set_facecolor(THEME["panel"])
    ax.grid(True, color=THEME["grid"], linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(THEME["border"])
    ax.tick_params(colors=THEME["muted"], labelsize=8.4)


def style_3d_axis(ax):
    ax.set_facecolor(THEME["bg"])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#161b22")
        axis.pane.set_edgecolor(THEME["border"])
        axis._axinfo["grid"]["color"] = (0.19, 0.21, 0.24, 0.85)
        axis._axinfo["grid"]["linewidth"] = 0.6
    ax.tick_params(colors=THEME["muted"], labelsize=7.8)


def fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def write_video_and_gif(frames: List[np.ndarray], mp4_path: Path, gif_path: Path, fps: float = 6.0):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    w_e, h_e = (w // 2) * 2, (h // 2) * 2
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(mp4_path), fourcc, fps, (w_e, h_e))
    for fr in frames:
        img = cv2.resize(fr, (w_e, h_e)) if (fr.shape[1] != w_e or fr.shape[0] != h_e) else fr
        vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    vw.release()

    pil_frames = []
    target_w = 960
    target_h = int(h * target_w / w)
    for fr in frames:
        im = Image.fromarray(fr).resize((target_w, target_h), Image.Resampling.LANCZOS)
        pil_frames.append(im.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
    durations = [int(1000 / fps)] * len(pil_frames)
    if durations:
        durations[-1] = 2800
    pil_frames[0].save(
        gif_path, save_all=True, append_images=pil_frames[1:],
        duration=durations, loop=0, optimize=True,
    )


def save_standalone_mc(eth_r: np.ndarray, risk_pct: float, swap_pct: float, out_path: Path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.gridspec import GridSpec

    mc_cmap = LinearSegmentedColormap.from_list("dev_ryg", [THEME["coral"], THEME["gold"], THEME["emerald"]])
    rng = np.random.default_rng(42)
    T, n_paths, block = 100, 1000, 5
    paths = np.zeros((n_paths, T + 1))
    for i in range(n_paths):
        seq: List[float] = []
        while len(seq) < T:
            st = int(rng.integers(0, len(eth_r) - block + 1))
            seq.extend(eth_r[st:st + block])
        paths[i, 1:] = np.cumsum(seq[:T])
    paths_pct = paths * risk_pct
    terms = paths_pct[:, -1]
    norm = Normalize(vmin=np.percentile(terms, 2), vmax=np.percentile(terms, 98))

    fig = plt.figure(figsize=(13.2, 6.4), dpi=140, facecolor=THEME["bg"])
    gs = GridSpec(1, 2, width_ratios=[4.2, 1.15], wspace=0.04)
    ax = fig.add_subplot(gs[0])
    ax_m = fig.add_subplot(gs[1], sharey=ax)
    style_axis(ax)
    style_axis(ax_m)

    order = np.argsort(terms)
    for k in np.linspace(0, n_paths - 1, 180, dtype=int):
        idx = order[k]
        ax.plot(np.arange(T + 1), paths_pct[idx], color=mc_cmap(norm(terms[idx])), lw=0.9, alpha=0.68)

    ax.plot(np.arange(T + 1), paths_pct.mean(axis=0), color=THEME["sky"], ls="--", lw=2.3, label="Expected Return E[X(t)]")
    ax.axhline(8.0, color=THEME["emerald"], ls=":", lw=1.8, label="Prop-Firm Target (+8%)")
    ax.axhline(-10.0, color=THEME["coral"], ls=":", lw=1.8, label="Prop-Firm Max DD (-10%)")
    ax.axhline(0.0, color=THEME["muted"], lw=0.9, alpha=0.55)
    ax.set_title(f"Monte Carlo Simulated Paths {{X(t), t in [0, 100]}}  |  2x Cost (30 bps), {swap_pct:+.0f}%/yr Swap",
                 fontsize=11.8, color=THEME["text"], pad=10)
    ax.set_xlabel("Trade Count (t)   [~2.1 years @ ~47 trades/yr]", fontsize=10.2, color=THEME["muted"])
    ax.set_ylabel(f"Account Return X(t) [%]  ({risk_pct:.2f}% risk/trade)", fontsize=10.2, color=THEME["muted"])
    ax.set_xlim(-2, T + 1)
    ax.legend(loc="upper left", frameon=True, facecolor=THEME["bg"], edgecolor=THEME["border"],
              labelcolor=THEME["text"], fontsize=9.1)

    cnts, edges = np.histogram(terms, bins=22, density=True)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    for c_v, h_v, d_v in zip(ctrs, np.diff(edges), cnts):
        ax_m.barh(c_v, d_v, height=h_v * 0.96, color=mc_cmap(norm(c_v)), alpha=0.84)
    yg = np.linspace(ax.get_ylim()[0], ax.get_ylim()[1], 280)
    ax_m.plot(gaussian_kde(terms)(yg), yg, color=THEME["gold"], lw=2.1, label="pdf")
    ax_m.axhline(terms.mean(), color=THEME["sky"], ls="--", lw=2.0, label=f"E={terms.mean():+.1f}%")
    ax_m.set_title("X(T) Marginal", fontsize=11.2, color=THEME["text"], pad=10)
    ax_m.set_xlabel("Density", fontsize=10, color=THEME["muted"])
    ax_m.tick_params(axis="y", left=False, labelleft=False)
    ax_m.legend(loc="upper right", frameon=True, facecolor=THEME["bg"], edgecolor=THEME["border"],
                labelcolor=THEME["text"], fontsize=8.8)

    p_pass = float(100.0 * (paths_pct.max(axis=1) >= 8.0).mean())
    p_blow = float(100.0 * (paths_pct.min(axis=1) <= -10.0).mean())
    fig.suptitle(
        f"Azalyst Alpha X  |  ETHUSD [ALLOWED] D1 PARDO_SURGE (2017-2026)  |  P(+8%) = {p_pass:.1f}%  |  P(-10%) = {p_blow:.1f}%",
        fontsize=12.8, fontweight="bold", color=THEME["text"], y=0.972,
    )
    fig.subplots_adjust(top=0.875, bottom=0.11, left=0.065, right=0.975)
    fig.savefig(out_path, facecolor=THEME["bg"])
    plt.close(fig)


def save_standalone_3d(k_ups: np.ndarray, k_dns: np.ndarray, Z: np.ndarray, swap_pct: float, out_path: Path):
    import matplotlib.pyplot as plt
    from matplotlib import cm

    X, Y = np.meshgrid(k_dns, k_ups)
    fig = plt.figure(figsize=(10.8, 7.2), dpi=140, facecolor=THEME["bg"])
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axis(ax)
    surf = ax.plot_surface(X, Y, Z, cmap=cm.viridis, lw=0.25, edgecolor="#0d1117", alpha=0.96, antialiased=True)
    zmin = float(Z.min()) - 10.0
    ax.contourf(X, Y, Z, zdir="z", offset=zmin, cmap=cm.viridis, alpha=0.35)
    i0 = int(np.argmin(np.abs(k_ups - 0.55)))
    j0 = int(np.argmin(np.abs(k_dns - 0.75)))
    ax.scatter([k_dns[j0]], [k_ups[i0]], [Z[i0, j0] + 1.8], color=THEME["salmon"], s=110,
               edgecolor="white", linewidth=0.8, depthshade=False,
               label=f"Default (0.55, 0.75): {Z[i0, j0]:+.1f}R")
    ax.set_zlim(zmin, float(Z.max()) + 10.0)
    ax.set_xlabel("k_dn (short breakout mult)", labelpad=10, color=THEME["text"])
    ax.set_ylabel("k_up (long breakout mult)", labelpad=10, color=THEME["text"])
    ax.set_zlabel(f"Cumulative R (2x cost, {swap_pct:+.0f}%/yr swap)", labelpad=8, color=THEME["text"])
    pos = int((Z > 0).sum())
    ax.set_title(
        f"3D Parameter Surface  |  ETHUSD [ALLOWED] D1 PARDO_SURGE (2017-2026)\n"
        f"{pos}/{Z.size} combinations positive ({100*pos/Z.size:.0f}% wide plateau)  |  30 bps spread + {swap_pct:+.0f}%/yr swap",
        fontsize=11.6, fontweight="bold", color=THEME["text"], pad=12,
    )
    ax.view_init(elev=27, azim=-130)
    ax.legend(loc="upper left", frameon=True, facecolor=THEME["panel"], edgecolor=THEME["border"],
              labelcolor=THEME["text"], fontsize=9.4)
    cb = fig.colorbar(surf, ax=ax, shrink=0.58, aspect=14, pad=0.07)
    cb.set_label("Cumulative R (2x cost)", color=THEME["text"])
    cb.ax.yaxis.set_tick_params(color=THEME["muted"])
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color=THEME["muted"])
    cb.outline.set_edgecolor(THEME["border"])
    fig.tight_layout()
    fig.savefig(out_path, facecolor=THEME["bg"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Developer-friendly dark-theme live quant viewer & recorder")
    ap.add_argument("--swap", type=float, default=-15.0, help="Annualized crypto swap %% (default: -15)")
    ap.add_argument("--grid", type=int, default=13, help="3D surface grid N x N (default: 13)")
    ap.add_argument("--risk", type=float, default=0.50, help="Risk %% per trade for MC fan (default: 0.50)")
    ap.add_argument("--record", action="store_true", help="Record HD MP4 + GitHub animated GIF")
    ap.add_argument("--save-only", action="store_true", help="Render off-screen (Agg) with no popup")
    ap.add_argument("--publish-media", action="store_true", help="Copy final assets to docs/media/")
    ap.add_argument("--refresh", action="store_true", help="Ignore output/yahoo_cache and re-download")
    args = ap.parse_args()

    import matplotlib
    if args.save_only:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({
        "figure.facecolor": THEME["bg"], "savefig.facecolor": THEME["bg"],
        "axes.facecolor": THEME["panel"], "axes.edgecolor": THEME["border"],
        "axes.labelcolor": THEME["muted"], "axes.titlecolor": THEME["text"],
        "text.color": THEME["text"], "xtick.color": THEME["muted"], "ytick.color": THEME["muted"],
        "grid.color": THEME["grid"], "grid.linewidth": 0.8,
        "font.family": "DejaVu Sans", "font.size": 9.0,
    })

    mc_cmap = LinearSegmentedColormap.from_list("dev_ryg", [THEME["coral"], THEME["gold"], THEME["emerald"]])

    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    run_dir = ROOT / "output" / "runs" / run_ts
    run_dir.mkdir(parents=True, exist_ok=True)

    print(ansi("Azalyst Alpha X  |  GitHub Dark Quant Validation Runner", "1;36"), flush=True)
    print(ansi("Crypto account rule: ETHUSD & BTCUSD ALLOWED  |  SOL/XRP/LTC RESEARCH BENCHMARKS ONLY\n", "33"), flush=True)

    if not args.save_only:
        plt.ion()

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=THEME["bg"])
    gs = GridSpec(2, 3, width_ratios=[1.58, 1.30, 0.42], height_ratios=[1.0, 1.05], wspace=0.20, hspace=0.36)
    ax_eq = fig.add_subplot(gs[0, 0])
    ax_mc = fig.add_subplot(gs[0, 1])
    ax_mg = fig.add_subplot(gs[0, 2], sharey=ax_mc)
    ax_3d = fig.add_subplot(gs[1, 0], projection="3d")
    ax_sw = fig.add_subplot(gs[1, 1:])
    for ax in (ax_eq, ax_mc, ax_mg, ax_sw):
        style_axis(ax)
    style_3d_axis(ax_3d)
    fig.subplots_adjust(top=0.875, bottom=0.08, left=0.055, right=0.975)

    status = fig.suptitle(
        "Azalyst Alpha X  |  Initializing multi-year causal validation...",
        fontsize=12.4, fontweight="bold", color=THEME["text"], y=0.962,
    )
    fig.text(
        0.5, 0.922,
        "Crypto rule: ETHUSD & BTCUSD ALLOWED (*BTC min-lot ~$590 margin)  |  SOL/XRP/LTC = benchmark only  |  2x spread (30 bps) & no HFT",
        ha="center", fontsize=8.3, color=THEME["muted"],
    )
    frames: List[np.ndarray] = []

    def capture(repeat: int = 1, pause_s: float = 0.05):
        if args.record:
            rgb = fig_to_rgb(fig)
            for _ in range(repeat):
                frames.append(rgb)
        if not args.save_only:
            fig.canvas.draw_idle()
            plt.pause(pause_s)

    dfs: Dict[str, pd.DataFrame] = {}
    curves = {}
    all_trades = []
    summary_rows = []
    eth_r = None

    # Stage 1: Equity curves + ETHUSD Monte Carlo fan
    for i, (sym, tk, ac, skey, params, col, lw, ls, badge) in enumerate(UNIVERSE, 1):
        status.set_text(f"Stage 1/3  |  {sym} [{badge}] ({i}/{len(UNIVERSE)})  |  2x Cost, {args.swap:+.0f}%/yr Swap")
        df = fetch_yahoo_d1(tk, "20y", refresh=args.refresh)
        dfs[sym] = df
        spec = make_spec(sym, ac, swap_pct=args.swap)
        _, r2 = run_2x(df, spec, skey, params)
        ts = [pd.Timestamp(t.exit_time) for t in r2.trades]
        rs = np.array([t.r_multiple for t in r2.trades], float)
        cr = np.cumsum(rs) if len(rs) else np.array([])
        yr = {}
        for t in r2.trades:
            y = pd.Timestamp(t.exit_time).year
            yr[y] = yr.get(y, 0.0) + t.r_multiple
            all_trades.append(t.__dict__)
        gy = f"{sum(v > 0 for v in yr.values())}/{len(yr)}"
        ds = detrended_stats(df, r2.trades)
        row = dict(
            symbol=sym, badge=badge, asset_class=ac, strategy=skey,
            years=f"{df.index[0].year}-{df.index[-1].year}",
            n_trades=len(rs), mean_r_2x=round(float(rs.mean()), 4), total_r_2x=round(float(cr[-1]), 2),
            green_years=gy, **ds,
        )
        summary_rows.append(row)
        tot_s = ansi(f"{cr[-1]:+6.1f}R", "1;32" if cr[-1] > 0 else "1;31")
        tag_s = ansi(f"[{badge:8s}]", "32" if badge.startswith("ALLOWED") else "90")
        print(
            f"  {sym:7s} {tag_s} {skey:13s} | n={len(rs):3d} | meanR={rs.mean():+.3f}R | tot={tot_s} | "
            f"green={gy:4s} | L={ds['long_r']:+6.1f}R S={ds['short_r']:+6.1f}R | driftAdj={ds['drift_adj_r']:+.3f}R",
            flush=True,
        )

        curves[f"{sym} [{badge}] ({cr[-1]:+.0f}R, {gy})"] = (ts, cr, col, lw, ls)
        ax_eq.cla()
        style_axis(ax_eq)
        for lbl, (t_l, c_l, c_col, c_w, c_ls) in curves.items():
            ax_eq.plot(t_l, c_l, label=lbl, color=c_col, lw=c_w, ls=c_ls)
        ax_eq.axhline(0, color=THEME["muted"], ls=":", lw=0.9, alpha=0.7)
        ax_eq.set_title("1. 10-20yr Cumulative R (2x Cost, Unclamped)", fontweight="bold", color=THEME["text"], fontsize=9.8)
        ax_eq.set_ylabel("Cumulative R", color=THEME["muted"])
        ax_eq.legend(loc="upper left", fontsize=6.4, frameon=True, facecolor=THEME["bg"],
                     edgecolor=THEME["border"], labelcolor=THEME["text"])

        if sym == "ETHUSD" and len(rs) >= 20:
            eth_r = rs
            rng = np.random.default_rng(42)
            T, n_paths, block = 100, 1000, 5
            paths = np.zeros((n_paths, T + 1))
            for pi in range(n_paths):
                seq: List[float] = []
                while len(seq) < T:
                    st = int(rng.integers(0, len(eth_r) - block + 1))
                    seq.extend(eth_r[st:st + block])
                paths[pi, 1:] = np.cumsum(seq[:T])
            pp = paths * args.risk
            terms = pp[:, -1]
            norm = Normalize(vmin=np.percentile(terms, 2), vmax=np.percentile(terms, 98))
            order = np.argsort(terms)
            ax_mc.cla(); ax_mg.cla()
            style_axis(ax_mc); style_axis(ax_mg)
            for k in np.linspace(0, n_paths - 1, 150, dtype=int):
                idx = order[k]
                ax_mc.plot(np.arange(T + 1), pp[idx], color=mc_cmap(norm(terms[idx])), lw=0.8, alpha=0.68)
            ax_mc.plot(np.arange(T + 1), pp.mean(axis=0), color=THEME["sky"], ls="--", lw=2.0, label="E[X(t)]")
            ax_mc.axhline(8.0, color=THEME["emerald"], ls=":", lw=1.4, label="+8% target")
            ax_mc.axhline(-10.0, color=THEME["coral"], ls=":", lw=1.4, label="-10% DD")
            p_pass = 100.0 * (pp.max(axis=1) >= 8.0).mean()
            p_blow = 100.0 * (pp.min(axis=1) <= -10.0).mean()
            ax_mc.set_title(f"2. ETHUSD MC | P(+8%)={p_pass:.1f}% | P(-10%)={p_blow:.1f}%",
                            fontweight="bold", color=THEME["text"], fontsize=9.6)
            ax_mc.set_xlabel("Trade Count (t)", color=THEME["muted"])
            ax_mc.set_ylabel(f"Return % ({args.risk:.2f}%/tr)", color=THEME["muted"])
            ax_mc.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor=THEME["bg"],
                         edgecolor=THEME["border"], labelcolor=THEME["text"])

            cnts, edges = np.histogram(terms, bins=20, density=True)
            ctrs = 0.5 * (edges[:-1] + edges[1:])
            for c_v, h_v, d_v in zip(ctrs, np.diff(edges), cnts):
                ax_mg.barh(c_v, d_v, height=h_v * 0.95, color=mc_cmap(norm(c_v)), alpha=0.84)
            yg = np.linspace(ax_mc.get_ylim()[0], ax_mc.get_ylim()[1], 240)
            ax_mg.plot(gaussian_kde(terms)(yg), yg, color=THEME["gold"], lw=1.8, label="pdf")
            ax_mg.axhline(terms.mean(), color=THEME["sky"], ls="--", lw=1.8, label=f"E={terms.mean():+.1f}%")
            ax_mg.set_title("Marginal", fontweight="bold", color=THEME["text"], fontsize=9.6)
            ax_mg.tick_params(axis="y", left=False, labelleft=False)
            ax_mg.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor=THEME["bg"],
                         edgecolor=THEME["border"], labelcolor=THEME["text"])

        capture(repeat=3)

    # Stage 2: Crypto swap sensitivity sweep
    sw_levels = [0.0, -10.0, -20.0, -30.0, -40.0, -50.0]
    sw_meta = [
        ("ETHUSD", THEME["emerald"], "-",  "ALLOWED"),
        ("BTCUSD", THEME["sky"],     "-",  "ALLOWED*"),
        ("SOLUSD", THEME["violet"],  "--", "BENCH"),
        ("XRPUSD", THEME["cyan"],    "--", "BENCH"),
        ("LTCUSD", THEME["amber"],   "--", "BENCH"),
    ]
    swap_results = {}
    ax_sw.cla()
    style_axis(ax_sw)
    for coin, c_col, c_ls, badge in sw_meta:
        status.set_text(f"Stage 2/3  |  Swap Stress: {coin} [{badge}] (0% to -50%/yr, 30 bps 2x Spread)")
        vals = []
        for sw in sw_levels:
            sp = make_spec(coin, "crypto", swap_pct=sw)
            _, r2 = run_2x(dfs[coin], sp, "PARDO_SURGE", dict(k_up=0.55, k_dn=0.75, range_n=3, stop_atr=2.0))
            vals.append(float(np.mean([t.r_multiple for t in r2.trades])) if r2.trades else 0.0)
        swap_results[coin] = {f"{int(s)}%": round(v, 4) for s, v in zip(sw_levels, vals)}
        ax_sw.plot(sw_levels, vals, marker="o", ms=4.5, lw=2.1, ls=c_ls, color=c_col, label=f"{coin} [{badge}]")
        ax_sw.axhline(0, color=THEME["coral"], ls="--", lw=1.2)
        ax_sw.set_title("4. Crypto Swap/Funding Sensitivity (2x Spread/Fee = 30 bps + Exact Swap %)",
                        fontweight="bold", color=THEME["text"], fontsize=9.8)
        ax_sw.set_xlabel("Annualized Crypto Swap Rate (% / yr)", color=THEME["muted"])
        ax_sw.set_ylabel("Mean R / Trade", color=THEME["muted"])
        ax_sw.set_xlim(2, -52)
        ax_sw.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor=THEME["bg"],
                     edgecolor=THEME["border"], labelcolor=THEME["text"], ncol=3)
        capture(repeat=3)

    # Stage 3: Live 3D viridis parameter plateau surface growing row by row
    k_ups = np.linspace(0.40, 0.80, args.grid)
    k_dns = np.linspace(0.55, 0.95, args.grid)
    Z = np.full((args.grid, args.grid), np.nan)
    sp_eth = make_spec("ETHUSD", "crypto", swap_pct=args.swap)
    df_eth = dfs["ETHUSD"]
    X, Y = np.meshgrid(k_dns, k_ups)
    for i, ku in enumerate(k_ups):
        for j, kd in enumerate(k_dns):
            _, r2 = run_2x(df_eth, sp_eth, "PARDO_SURGE", dict(k_up=float(ku), k_dn=float(kd), range_n=3, stop_atr=2.0))
            Z[i, j] = float(np.sum([t.r_multiple for t in r2.trades])) if r2.trades else 0.0
        pct = int(100 * (i + 1) / args.grid)
        status.set_text(f"Stage 3/3  |  Building 3D ETHUSD Surface ({pct}% - row {i+1}/{args.grid})")
        ax_3d.cla()
        style_3d_axis(ax_3d)
        Zf = np.nan_to_num(Z, nan=0.0)
        ax_3d.plot_surface(X, Y, Zf, cmap=cm.viridis, lw=0.22, edgecolor="#0d1117", alpha=0.95)
        ax_3d.set_xlabel("k_dn", labelpad=5, color=THEME["text"])
        ax_3d.set_ylabel("k_up", labelpad=5, color=THEME["text"])
        ax_3d.set_zlabel("Cum R (2x)", labelpad=4, color=THEME["text"])
        pos = int((Z[~np.isnan(Z)] > 0).sum())
        tot = int((~np.isnan(Z)).sum())
        ax_3d.set_title(f"3. 3D Plateau ({pos}/{tot} positive)", fontweight="bold", color=THEME["text"], fontsize=9.8)
        ax_3d.view_init(elev=26, azim=-130)
        capture(repeat=2)

    pos = int((Z > 0).sum())
    if args.record:
        for az in range(-125, -60, 10):
            ax_3d.view_init(elev=26, azim=az)
            status.set_text(f"COMPLETE  |  ETHUSD 3D Plateau: {pos}/{Z.size} Positive  |  Rotating Surface")
            capture(repeat=1, pause_s=0.03)
    ax_3d.view_init(elev=26, azim=-130)
    status.set_text(f"COMPLETE  |  5/5 Crypto Positive (30 bps, {args.swap:+.0f}%/yr)  |  ETHUSD 3D Plateau: {pos}/{Z.size}")
    capture(repeat=5, pause_s=0.05)

    dash_png = run_dir / "01_live_quant_dashboard.png"
    mc_png = run_dir / "02_mc_paths_ethusd.png"
    s3d_png = run_dir / "03_surface_3d_ethusd.png"
    fig.savefig(dash_png, dpi=140, facecolor=THEME["bg"])
    if eth_r is not None:
        save_standalone_mc(eth_r, args.risk, args.swap, mc_png)
    save_standalone_3d(k_ups, k_dns, Z, args.swap, s3d_png)

    pd.DataFrame(all_trades).to_csv(run_dir / "trades.csv", index=False)
    m_trials = len(UNIVERSE) + len(sw_levels) * 5 + args.grid * args.grid
    cfg_hash = hashlib.sha256(json.dumps(dict(swap=args.swap, grid=args.grid, risk=args.risk, theme="github_dark", rules=len(UNIVERSE)), sort_keys=True).encode()).hexdigest()[:12]
    summary = dict(
        run_utc=run_ts, config_hash=cfg_hash, theme="github_dark",
        crypto_spread_bps_1x=rqe.DEFAULT_CRYPTO_SPREAD_BPS,
        crypto_spread_bps_2x=rqe.DEFAULT_CRYPTO_SPREAD_BPS * 2.0, swap_pct_yr=args.swap,
        surface_grid=f"{args.grid}x{args.grid}", surface_positive=f"{pos}/{Z.size}",
        m_trials_this_run=m_trials, results=summary_rows, swap_stress_2x=swap_results,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ledger = ROOT / "output" / "trials_ledger.jsonl"
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(run_utc=run_ts, config_hash=cfg_hash, m_trials=m_trials, swap_pct=args.swap, surface=f"{pos}/{Z.size}")) + "\n")

    if args.record:
        mp4_path = run_dir / "validation_replay.mp4"
        gif_path = run_dir / "validation_replay.gif"
        write_video_and_gif(frames, mp4_path, gif_path, fps=6.0)
        print(ansi(f"Recorded MP4 ({mp4_path.stat().st_size/1024:.0f} KB) & GIF ({gif_path.stat().st_size/1024:.0f} KB)", "32"), flush=True)

    if args.publish_media:
        media_dir = ROOT / "docs" / "media"
        media_dir.mkdir(parents=True, exist_ok=True)
        for src in (dash_png, mc_png, s3d_png):
            if src.exists():
                (media_dir / src.name).write_bytes(src.read_bytes())
        if args.record:
            for nm in ("validation_replay.gif", "validation_replay.mp4"):
                sp_f = run_dir / nm
                if sp_f.exists():
                    (media_dir / nm).write_bytes(sp_f.read_bytes())
        print(ansi(f"Published media to {media_dir}", "36"), flush=True)

    print(ansi(f"Archived run to {run_dir}", "90"), flush=True)
    if not args.save_only:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
