"""Cross-check the portable rule library without private books or market data."""

import hashlib
import json
from pathlib import Path

from audit.schema import BOOK_FILES, EXPECTED_KEYS, RULE_INPUTS
from rules_loader import active_library, index_rules_by_id, load_all_rules

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_bytes())


def test_raw_files_match_reviewed_inputs():
    master = index_rules_by_id(load_all_rules())
    manifest = read("audit/sources.json")["hashes"]
    seen = set()
    for book, names in BOOK_FILES:
        for name in names:
            content = (RULE_INPUTS / name).read_bytes()
            assert hashlib.sha256(content).hexdigest() == manifest[name]
            for row in json.loads(content):
                assert list(row) == EXPECTED_KEYS
                rid = row["rule_id"]
                assert rid not in seen
                seen.add(rid)
                assert master[rid]["book_id"] == book
                assert master[rid]["source_file"] == name
    assert seen == master.keys()
    assert {p.name for p in RULE_INPUTS.iterdir()} == {
        name for _, files in BOOK_FILES for name in files
    }


def test_scope_and_ledgers_cover_the_expected_records():
    master = index_rules_by_id(load_all_rules())
    scopes = active_library()
    assert set(scopes) == {
        rid for rid, row in master.items() if row["qa_status"] == "scope_checked"
    }
    ledger = read("audit/rules.json")
    assert len(ledger) == len(master)
    assert {item["rule_id"] for item in ledger} == master.keys()
    for row in ledger:
        rule = master[row["rule_id"]]
        assert row["status"] == rule["qa_status"]
        assert row["citation"] == rule["citation"]
    cutoffs = read("audit/thresholds.json")
    assert len(cutoffs) == 1006
    assert all(row["rule_id"] in master for row in cutoffs)
    assert read("audit/conflicts.json") == read("master_rules.json")["conflicts"]
