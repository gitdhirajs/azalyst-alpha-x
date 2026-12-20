from datetime import timedelta
import pandas as pd
from test_alpha import NOW, CFG, RULES, sample
from run_scanner import inspect


def test_replay_with_future_higher_bars(tmp_path):
    df = sample()
    df.index = pd.date_range(end=NOW - timedelta(minutes=15), periods=100, freq="15min")
    # Small moves prevent a constant historical series triggering the bad-tick veto.
    df.iloc[:-7, 3] = [1.101 if k % 2 else 1.102 for k in range(len(df) - 7)]
    h = {}
    for k, hours in [("H1", 1), ("H4", 4), ("D1", 24)]:
        f = sample()
        f.index = pd.date_range(
            end=NOW + timedelta(hours=hours * 5), periods=100, freq=f"{hours}h"
        )
        f.iloc[:, 3] = 1.1
        h[k] = f

    def evaluate():
        return inspect(
            "EURUSD",
            (df, h, "YAHOO REFERENCE", None),
            pd.Timestamp(NOW),
            CFG,
            RULES,
            None,
            {},
            tmp_path,
        )

    a = evaluate()
    assert (
        a["status"] == "watch"
        and "CHECK NEWS" in a["message"]
        and "DD UNKNOWN" in a["message"]
    )
    assert "lots" not in a["message"]
    image = (tmp_path / a["card"]).read_bytes()
    for f in h.values():
        f.loc[f.index >= NOW, "Close"] = 0.1
    b = evaluate()
    assert a == b and (tmp_path / b["card"]).read_bytes() == image
