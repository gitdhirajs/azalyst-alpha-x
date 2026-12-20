"""Audit-gated rules. A compact signed-off subset is enough on the server."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def index_rules_by_id(rules):
    out = {r["rule_id"]: r for r in rules}
    if len(out) != len(rules):
        raise ValueError("Duplicate rule")
    return out


def load_all_rules(path=ROOT / "master_rules.json"):
    rules = json.loads(Path(path).read_bytes())["rules"]
    if len(index_rules_by_id(rules)) != 574:
        raise ValueError("Incomplete master")
    return rules


def active_library():
    approved = json.loads((ROOT / "audit/scopes.json").read_bytes())
    if (ROOT / "master_rules.json").exists():
        index = index_rules_by_id(load_all_rules())
        if any(index[i][k] != v for i, row in approved.items() for k, v in row.items()):
            raise ValueError("Review scope differs from master")
    if len(approved) != 10 or any(
        r["qa_status"] != "scope_checked"
        or r["fx_gold_fit"] == "skip"
        or not r["citation"]
        for r in approved.values()
    ):
        raise ValueError("Unaudited signal")
    return approved
