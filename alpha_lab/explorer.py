"""Standalone chart browser. Only pre-entry candles are included."""

import json
import math
from pathlib import Path

import pandas as pd

from .engine import DAY, DB, OUT, SOURCES, UNIVERSE, agg, getraw
from .report import META, stamp


def build():
    data = dict(info={}, examples={}, short=[])
    pool = pd.read_csv(OUT / "individual.csv").set_index(["symbol", "model", "year"])
    for _, row in pd.read_csv(OUT / "shortlist.csv").iterrows():
        data["short"].append(
            [
                row.symbol,
                row.model,
                int(row.n_2025 + row.n_2026),
                row.net_2025,
                row.net_2026,
                row.combined,
            ]
        )
    for s in UNIVERSE:
        found = []
        cache = {}
        data["examples"][s] = found
        a = getraw(s, "M15")
        m = getraw(s, "M5")
        for label in ("M15", "M5", "M15.extra", "M5.extra"):
            result = json.loads((DB / f"{s}.{label}.json").read_bytes())
            latest = {}
            for tr in result["trades"]:
                latest[tr[0]] = tr
            for k, tr in latest.items():
                v = result["models"][k]
                if v["kind"] in ("control", "benchmark"):
                    continue
                source = SOURCES[v["source"]]
                if k not in data["info"]:
                    data["info"][k] = dict(
                        name=source["strategy_name"],
                        kind=v["kind"],
                        regime=str(
                            source["market_regime"].get("primary_regime", "")
                        ).replace("_", " "),
                        rule=(
                            "Seven same-color candles, eight on GBPJPY, CHFJPY and GBPCHF. Fade at broker open with 30 pip stop"
                            if k == "LIEN_S13"
                            else v["logic"]
                        ),
                        ref=v["source"]
                        + " · "
                        + " / ".join(
                            map(str, source["exact_page_and_figure_refs"][:2])
                        )[:340],
                    )
                _, j, e, side, p, sl, tp, value, why, lots, risk, *_ = tr
                tf = v["tf"]
                entry = tf.split("+")[-1].strip()
                if entry == "intraday":
                    entry = "M15"
                if entry not in cache:
                    if entry == "M15":
                        fr = a
                    elif entry == "M5":
                        fr = m
                    elif entry == "D1":
                        fr = pd.read_parquet(DAY / (s + ".D1.pq"))
                        fr.index = fr.index.normalize()
                    else:
                        fr = agg(
                            m if entry == "M10" else a,
                            {
                                "M30": "30min",
                                "H1": "1h",
                                "H4": "4h",
                                "W1": "W-MON",
                                "M10": "10min",
                            }[entry],
                        )
                    cache[entry] = fr[["open", "high", "low", "close"]]
                frame = cache[entry]
                i = (
                    frame.index.searchsorted(pd.Timestamp(j, unit="s"), side="right")
                    - 1
                )
                f = frame.iloc[max(0, i - 52) : i]
                if not len(f):
                    continue
                assert f.index[-1] < frame.index[i] <= pd.Timestamp(j, unit="s")
                perf = []
                for y in [2025, 2026]:
                    if (s, k, y) in pool.index:
                        g = pool.loc[s, k, y]
                        perf.append(
                            f"{y} · {int(g.n)} trades · USD {g.net:+.2f} net · USD {g.dd:.2f} drawdown"
                        )
                found.append(
                    dict(
                        k=k,
                        tf=tf,
                        side=side,
                        at=stamp(j),
                        p=p,
                        sl=sl,
                        tp=tp,
                        vol=lots,
                        risk=lots * risk,
                        digits=round(-math.log10(META[s]["point"])),
                        bars=f.values.tolist(),
                        start=str(f.index[0])[:16],
                        last=str(f.index[-1])[:16],
                        perf="    /    ".join(perf),
                    )
                )
        found.sort(key=lambda x: x["at"], reverse=True)
    tpl = Path(__file__).with_name("explorer.template.htm").read_text(encoding="utf8")
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (OUT / "Explorer.html").write_text(tpl.replace("PAYLOAD", payload), encoding="utf8")
    print(sum(len(v) for v in data["examples"].values()), "pre-entry charts")


if __name__ == "__main__":
    build()
