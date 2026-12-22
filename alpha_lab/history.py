"""Read existing FundingPips terminal history only. No selection or order calls."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt
import pandas as pd
import psutil

root = Path(__file__).resolve().parents[1]
save = root / "private/native_bars"
save.mkdir(exist_ok=True)
path = r"C:\Program Files\MetaTrader 5\terminal64.exe"
if not any(
    (p.info["exe"] or "").casefold() == path.casefold()
    for p in psutil.process_iter(["exe"])
):
    raise SystemExit("Terminal offline")
print("Attaching to open terminal", flush=True)
if not mt.initialize(path=path, timeout=9000):
    raise SystemExit("Terminal could not connect")
try:

    def ok():
        a = mt.account_info()
        return (
            a
            and mt.terminal_info().connected
            and "FundingPips" in a.server
            and a.currency == "USD"
        )

    assert ok()
    print("Connected", flush=True)
    for sym in json.loads((root / "instruments.json").read_bytes()):
        file = save / (sym + "_M5.parquet")
        if file.exists() or (root / "private/study/prices" / file.name).exists():
            continue
        info = mt.symbol_info(sym)
        if not info or not info.visible:
            print(sym, "not visible")
            continue
        print("request", sym, flush=True)
        for trial in range(3):
            raw = mt.copy_rates_range(
                sym,
                mt.TIMEFRAME_M5,
                datetime(2026, 1, 1, tzinfo=timezone.utc),
                datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc),
            )
            if raw is not None and len(raw) > 25000:
                break
            time.sleep(1)
        if raw is None or len(raw) < 10000:
            print(sym, "missing", mt.last_error()[0])
            continue
        assert ok()
        a = pd.DataFrame(raw)
        assert (
            a.time.is_monotonic_increasing
            and a.time.is_unique
            and (a.high >= a.low).all()
        )
        a.to_parquet(file.with_suffix(".tmp"), index=False)
        file.with_suffix(".tmp").replace(file)
        print(sym, len(a), flush=True)
finally:
    mt.shutdown()
