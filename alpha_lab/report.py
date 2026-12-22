"""Generate the audit trail, independent scorecards and single-slot Phase 1 replays."""

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from statistics import median

import pandas as pd

from .engine import DB, END, OUT, RAW, SOURCES, SPLIT, START, UNIVERSE, qty
from .run import MAJORS, STREAK

OUT.mkdir(parents=True, exist_ok=True)
META = {s: json.loads((RAW / (s + ".json")).read_bytes()) for s in UNIVERSE}


def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M")


def csvout(name, rows):
    data = pd.DataFrame(rows)
    data.to_csv(
        OUT / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.5f"
    )
    return data


def scope(k, s):
    a, n = k.split("_")
    i = int(n[1:])
    if SOURCES[k]["strategy_type"] not in (
        "entry_exit_module",
        "complete_trading_system",
    ):
        return "support only", SOURCES[k]["strategy_type"]
    if a == "VOLMAN":
        return "data", "Original 70-transaction bars unavailable"
    if a == "LIEN":
        if (
            UNIVERSE[s][1] != "forex"
            or (i in (6, 12) and s not in MAJORS)
            or (i == 3 and s != "GBPUSD")
            or (i == 13 and s not in STREAK)
        ):
            return "scope", "Outside pair list"
        if i == 23:
            return "scope", "USDJPY long only with DJI30 context"
        if i == 17:
            return "support only", "Intermarket bias, needs separate trigger"
        return (
            "data",
            "Needs release surprises, rates, options, intervention or paired event context",
        )
    if a == "CONNORS":
        if i == 12:
            return "support only", "Exit comparison requires an entry"
        if i in (1, 2):
            return "scope", "Individual US stocks and volume screen unavailable"
        if i in (7, 8, 9):
            return "data", "VIX or TRIN history missing"
        return "scope", "S&P CFD comparison only"
    if a == "BROOKS":
        return "scope", "US cash session example restricted to SPX500"
    if a == "RASCHKE":
        if i == 12:
            return "scope", "Matched gold M30 and S&P M15 examples only"
        if i == 10:
            return "data", "MOC cannot use the completed daily close for the same fill"
        if i in (13, 14, 15, 17):
            return "review", "Human geometry, trend or news context required"
        if i == 20:
            return "support only", "Dow bias indicator, no independent order"
        return "data", "Original news, exchange breadth, tick or TRIN series missing"
    if a == "THARP":
        if i in (11, 12):
            return "support only", "Protective or exit module"
        return (
            "review",
            "Needs external universe, calibrated model or discretionary pattern",
        )
    if a == "ELDER":
        return (
            ("review", "Divergence selection needs manual confirmation")
            if i == 4
            else ("data", "NH-NL breadth or options data unavailable")
        )
    if a == "ARONSON":
        return (
            ("data", "Original futures basket missing")
            if i == 4
            else ("scope", "S&P benchmark only")
        )
    if k == "PARDO_S01":
        return "review", "Unspecified channel periods"
    raise ValueError((k, s))


def score(trades, extra=False):
    bal = peak = 5000.0
    dd = gp = loss = 0.0
    wins = 0
    worst = 0
    for tr in trades:
        lots = tr[9]
        pnl = lots * (tr[13] - int(extra) * tr[12])
        gp += max(0, pnl)
        loss -= min(0, pnl)
        wins += int(pnl > 0)
        worst = min(worst, pnl)
        dd = max(dd, peak - bal - min(a[2] for a in tr[14]) * lots)
        bal += pnl
        peak = max(peak, bal)
        dd = max(dd, peak - bal)
    return dict(
        n=len(trades),
        net=bal - 5000.0,
        win_pct=100 * wins / len(trades) if trades else None,
        pf=gp / loss if loss else None,
        dd=dd,
        worst=worst,
    )


def trial(stream, begin, end, continuous=False):
    balance = peak = 5000.0
    prev = begin - 1
    available = begin * 86400
    active = set()
    floor = 4750.0
    date = -1
    chosen = []
    dd = 0

    def finish(why, day):
        return dict(
            result=why,
            elapsed=day - begin + 1,
            entries=len(chosen),
            net=balance - 5000.0,
            dd=dd,
        ), chosen

    for tr, s in stream:
        k, j, e, side, p, sl, tp, value, reason, _, risk, margin, cost, net, path = tr
        if j < available:
            continue
        day = j // 86400
        closed = e // 86400
        if day >= end:
            break
        if not continuous and day - prev > 30:
            return finish("inactive", prev + 30)
        size = qty(balance, risk, margin, META[s])
        if not size:
            continue
        for y, op, low in path:
            if y >= end:
                return finish("open", end - 1)
            if not continuous and (y - prev > 30 or (y - prev == 30 and closed > y)):
                return finish("inactive", prev + 30)
            if date != y:
                date = y
                floor = 0.95 * max(balance, balance + op * size)
            eq = balance + low * size
            dd = max(dd, peak - eq)
            if not continuous and eq <= max(4500.0, floor):
                return finish("drawdown", y)
        if closed >= end:
            return finish("open", end - 1)
        row = list(tr)
        row[9] = size
        chosen.append(row)
        available = e + (300 if k in M5_KEYS else 900)
        balance += net * size
        peak = max(peak, balance)
        dd = max(dd, peak - balance)
        prev = closed
        active.add(day)
        if not continuous:
            if balance <= max(4500.0, floor):
                return finish("drawdown", closed)
            if balance >= 5400 and len(active) >= 3:
                return finish("target", closed)
    if not continuous and end - prev > 30:
        return finish("inactive", prev + 30)
    return finish("open", end - 1)


M5_KEYS = set()


def run():
    book = {}
    cells = defaultdict(set)
    summary = []
    streams = defaultdict(list)
    checks = []
    latest = []
    single = []
    for s in UNIVERSE:
        for label in ("M15", "M5", "M15.extra", "M5.extra"):
            base = label.split(".")[0]
            data = json.loads((DB / f"{s}.{label}.json").read_bytes())
            assert (s, base) == (data["symbol"], data["base"])
            checks.append(
                dict(
                    symbol=s,
                    base=base,
                    compared_to="D1" if base == "M15" else "M15",
                    matching_ohlc_bars=data["verified"],
                    models=len(data["models"]),
                    fills=len(data["trades"]),
                )
            )
            if base == "M5":
                M5_KEYS.update(data["models"])
            for k, v in data["models"].items():
                if k == "LIEN_S13":
                    v["logic"] = (
                        "Seven same-color candles (eight on GBPJPY, CHFJPY, GBPCHF), fade at broker open with 30 pip stop"
                    )
                if k in book:
                    assert book[k] == v, k
                book[k] = v
                cells[v["source"], s].add(k)
            grouped = defaultdict(list)
            for tr in data["trades"]:
                (
                    k,
                    j,
                    e,
                    sign,
                    p,
                    sl,
                    tp,
                    out,
                    why,
                    vol,
                    risk,
                    margin,
                    cost,
                    net,
                    path,
                ) = tr
                assert (
                    j <= e
                    and (p - sl) * sign > 0
                    and (tp is None or (tp - p) * sign > 0)
                )
                assert (
                    vol * risk <= 10.00001
                    and vol >= META[s]["volume_min"]
                    and len(path)
                )
                year = 2025 if j < SPLIT.value // 10**9 else 2026
                group = grouped[k, year]
                if group:
                    assert group[-1][2] <= j
                group.append(tr)
                streams[k].append((tr, s))
                if j >= (END.value // 10**9) - 86400 * 8 and book[k]["kind"] not in (
                    "benchmark",
                    "control",
                ):
                    rec = SOURCES[book[k]["source"]]
                    latest.append(
                        dict(
                            symbol=s,
                            trigger_bar=stamp(j),
                            timeframe=book[k]["tf"],
                            side="long" if sign > 0 else "short",
                            stage=rec.get("market_regime", {}).get("primary_regime"),
                            model=k,
                            setup=rec["strategy_name"],
                            matched=book[k]["logic"],
                            entry=p,
                            stop=sl,
                            target=tp,
                            lots=vol,
                            risk=vol * risk,
                            status="historical research only",
                            reference=str(rec["exact_page_and_figure_refs"])[:220],
                        )
                    )
            for k in data["models"]:
                start = SPLIT if base == "M5" else START
                stream = [(tr, s) for y in (2025, 2026) for tr in grouped[k, y]]
                outcomes = Counter()
                hits = []
                for dt in pd.date_range(start, END - pd.Timedelta(days=90), freq="MS"):
                    day = dt.value // 86400000000000
                    result, _ = trial(stream, day, END.value // 86400000000000)
                    outcomes[result["result"]] += 1
                    if result["result"] == "target":
                        hits.append(result["elapsed"])
                single.append(
                    dict(
                        symbol=s,
                        model=k,
                        tf=book[k]["tf"],
                        windows=sum(outcomes.values()),
                        target=len(hits),
                        within_90=sum(d <= 90 for d in hits),
                        median_days=median(hits) if hits else None,
                        inactive=outcomes["inactive"],
                        drawdown=outcomes["drawdown"],
                        unfinished=outcomes["open"],
                    )
                )
            for row in data["records"]:
                k = row["model"]
                trades = grouped[k, row["year"]]
                assert len(trades) == row.get("trades", 0)
                assert row["signals"] == sum(
                    row.get(x, 0)
                    for x in ("busy", "invalid", "news", "size_skip", "trades")
                )
                summary.append(
                    dict(
                        symbol=s,
                        tf=book[k]["tf"],
                        kind=book[k]["kind"],
                        **row,
                        **score(trades),
                        double_cost_net=score(trades, True)["net"],
                    )
                )
    csvout("individual_challenges", single)
    csvout(
        "history_checks",
        pd.DataFrame(checks)
        .groupby(["symbol", "base", "compared_to"], as_index=False)
        .sum(),
    )
    pair = csvout(
        "individual",
        pd.DataFrame(summary).fillna(
            {k: 0 for k in ["invalid", "size_skip", "trades", "news", "busy"]}
        ),
    )
    matched = pd.DataFrame(latest).sort_values("trigger_bar", ascending=False)
    matched["opposite_same_bar"] = (
        matched.groupby(["symbol", "timeframe", "trigger_bar"]).side.transform(
            "nunique"
        )
        > 1
    )
    csvout("historical_matches", matched)
    matrix = []
    for k, r in SOURCES.items():
        for s in UNIVERSE:
            models = cells.get((k, s), set())
            status, reason = (
                ("tested", " | ".join(sorted(models))) if models else scope(k, s)
            )
            matrix.append(
                dict(
                    source=k,
                    symbol=s,
                    setup=r["strategy_name"],
                    category=r["strategy_type"],
                    source_timeframe=r["original_timeframe"],
                    status=status,
                    details=reason,
                )
            )
    csvout("coverage", matrix)
    csvout(
        "rules",
        [
            dict(
                model=k,
                **v,
                setup=SOURCES[v["source"]]["strategy_name"],
                original=SOURCES[v["source"]]["original_timeframe"],
                book_references=str(SOURCES[v["source"]]["exact_page_and_figure_refs"]),
            )
            for k, v in sorted(book.items())
        ],
    )
    results = []
    windows = []
    long_runs = []
    for k, v in book.items():
        stream = sorted(streams[k], key=lambda x: (x[0][1], x[1]))
        start = SPLIT if k in M5_KEYS else START
        SPLIT.value // 10**9
        periods = {}
        for year, begin, end in [(2025, START, SPLIT), (2026, SPLIT, END)]:
            if begin < start:
                continue
            _, picked = trial(
                stream, begin.value // 86400000000000, end.value // 86400000000000, True
            )
            stats = score(picked)
            stats["double_cost_net"] = score(picked, True)["net"]
            periods.update({f"{i}_{year}": x for i, x in stats.items()})
        runs = []
        for dt in pd.date_range(start, END - pd.Timedelta(days=90), freq="MS"):
            day = dt.value // 86400000000000
            result, _ = trial(stream, day, day + 90)
            long, _ = trial(stream, day, END.value // 86400000000000)
            long_runs.append(dict(model=k, start=str(dt.date()), **long))
            runs.append(result)
            windows.append(dict(model=k, start=str(dt.date()), **result))
        count = Counter(r["result"] for r in runs)
        days = [r["elapsed"] for r in runs if r["result"] == "target"]
        results.append(
            dict(
                model=k,
                tf=v["tf"],
                kind=v["kind"],
                **periods,
                windows=len(runs),
                targets=count["target"],
                target_pct=100 * len(days) / len(runs),
                median_days=median(days) if days else None,
                drawdown_breaches=count["drawdown"],
                inactivity=count["inactive"],
                unfinished=count["open"],
            )
        )
    csvout("windows", windows)
    csvout("through_cutoff", long_runs)
    pooled = csvout("account", results)
    print(
        "source records",
        len(SOURCES),
        "with tests",
        len(set(x["source"] for x in book.values())),
        "variants",
        len(book),
        "tested pairs",
        len(cells),
        "runs",
        len(summary),
        "fills",
        int(pair.n.sum()),
    )
    print("coverage", Counter(v["status"] for v in matrix))
    print(
        "total target windows",
        pooled.targets.sum(),
        Counter(x["result"] for x in long_runs),
    )
    # Descriptive stability screen. This uses both previously examined periods.
    eligible = pair[
        (pair.n >= 20)
        & (pair.double_cost_net > 0)
        & (~pair.kind.isin(["benchmark", "control"]))
    ]
    stable = eligible[eligible.year == 2025].merge(
        eligible[eligible.year == 2026],
        on=["symbol", "model", "tf", "kind"],
        suffixes=("_2025", "_2026"),
    )
    stable["combined"] = stable.net_2025 + stable.net_2026
    csvout("shortlist", stable.sort_values("combined", ascending=False))
    # Fix the cohort from 2025 alone and disclose 2026 performance for every survivor.
    selected = eligible[eligible.year == 2025].merge(
        pair[pair.year == 2026],
        on=["symbol", "model", "tf", "kind"],
        suffixes=("_2025", "_2026"),
    )
    csvout(
        "selected_2025", selected.sort_values("double_cost_net_2025", ascending=False)
    )
    print(
        "2025 selection",
        len(selected),
        "positive in next period",
        (selected.net_2026 > 0).sum(),
        "median",
        selected.net_2026.median(),
    )
    return pair, pooled


if __name__ == "__main__":
    run()
