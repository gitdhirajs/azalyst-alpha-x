"""Run from the project root after extract.py. Private evidence stays out of git."""

from schema import BOOK_FILES, EXPECTED_KEYS, RULE_INPUTS
from pathlib import Path
import os, json
from patches import clean, LEAK, reviewed
from extract import docs, cache
from collections import defaultdict, Counter
import re, hashlib, unicodedata, ast, subprocess

if not os.environ.get("CARVER_REPO"):
    raise RuntimeError("Set CARVER_REPO to the audited pysystemtrade checkout")
repo = Path(os.environ["CARVER_REPO"])
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()


def strict(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t).lower().replace("-\n", "").split())


def words(t):
    return set(re.findall("[a-z]{4,}", norm(t))) - set(
        "where above below over after from only when into then such with that this than long short trade price same".split()
    )


def numbers(t):
    return set(re.findall(r"(?<![a-z\d.])\d+(?:\.\d+)?", norm(t).replace(",", "")))


def expand(b, c):
    if b == "DOUGLAS":
        c = c.split(" (")[0]
    rom = [
        "",
        "i",
        "ii",
        "iii",
        "iv",
        "v",
        "vi",
        "vii",
        "viii",
        "ix",
        "x",
        "xi",
        "xii",
        "xiii",
        "xiv",
        "xv",
        "xvi",
        "xvii",
        "xviii",
        "xix",
        "xx",
        "xxi",
        "xxii",
        "xxiii",
        "xxiv",
        "xxv",
        "xxvi",
        "xxvii",
        "xxviii",
    ]

    def addr(s):
        if not s.isdigit():
            return rom.index(s)
        n = int(s)
        if b == "THARP":
            return (n + 20) // 2
        if b == "CONNORS":
            if n in (73, 74, 81, 82):
                raise ValueError("Missing page")
            return n + (6 if n < 73 else 4 if n < 81 else 2)
        return n + dict(VOLMAN=9, RASCHKE=4, BROOKS=30, PARDO=33, DOUGLAS=0).get(b, 16)

    a = set()
    for part in re.findall(
        r"\bpp?\.\s*((?:\d+|[xiv]+)(?:\s*[-–—,]\s*(?:\d+|[xiv]+))*)", c
    ):
        for ran in part.split(","):
            ends = re.split(r"\s*[-–—]\s*", ran.strip())
            a.update(range(addr(ends[0]), addr(ends[-1]) + 1))
    return sorted(a)


repo_files = {}
counts = Counter()


def code(c):
    blocks = []
    for item in c.split("; "):
        spec, *ranges = item.split(", ")
        f, _, sym = spec.partition("::")
        path = repo / f
        assert path.resolve().is_relative_to(repo.resolve())
        if f not in repo_files:
            repo_files[f] = path.read_text(encoding="utf8").splitlines()
        lines = repo_files[f]
        for ran in ranges:
            a, *rest = map(int, ran.replace("L", "").split("-"))
            z = rest[0] if rest else a
            assert 1 <= a <= z <= len(lines), (item, len(lines))
            blocks.extend(lines[a - 1 : z])
            counts["ranges"] += 1
        if sym:
            nodes = ast.parse("\n".join(lines)).body
            for piece in sym.split("."):
                node = next(
                    (o for o in nodes if getattr(o, "name", None) == piece), None
                )
                if node is None:
                    node = next(
                        o
                        for o in nodes
                        if isinstance(o, ast.Assign)
                        and any(getattr(z, "id", "") == piece for z in o.targets)
                    )
                    break
                nodes = node.body
            counts["symbols"] += 1
            assert a <= node.lineno <= z, (spec, node.lineno, a, z)
    return "\n".join(blocks)


data = {}
groups = defaultdict(list)
files = {b + ".pdf": sha(f) for (b, _), f in zip(BOOK_FILES, docs)}
for (b, fs), n in zip(BOOK_FILES, [40, 19, 13, 18, 12, 152, 67, 60, 14, 72, 64, 43]):
    before = len(data)
    for f in fs:
        path = RULE_INPUTS / f
        files[f] = sha(path)
        raw = json.loads(path.read_bytes(), object_pairs_hook=strict)
        for x in raw:
            i = x["rule_id"]
            assert list(x) == EXPECTED_KEYS and i not in data
            assert re.fullmatch(b + r"_(?:CH\d\d|M\d\d|APP)_R\d\d", i)
            assert x["codability"] in ("hybrid", "fully_codable")
            assert x["category"] in (
                "entry_setup",
                "exit_rule",
                "trend_filter",
                "macro_news_filter",
                "risk_sizing",
                "execution_guard",
            )
            assert all(
                isinstance(t, str)
                and t.strip()
                or t is None
                and k in EXPECTED_KEYS[7:-1]
                for k, t in x.items()
            )
            groups[i[:-2]].append(int(i[-2:]))
            x.update(book_id=b, source_file=f)
            data[i] = x
    assert len(data) - before == n
assert len(data) == 574
print(
    "gaps",
    [
        (k, set(range(1, max(v) + 1)) - set(v))
        for k, v in groups.items()
        if sorted(v) != list(range(1, max(v) + 1))
    ],
)
assert all(sorted(v) == list(range(1, max(v) + 1)) for v in groups.values())
docs_text = {
    b: [""] + json.loads((cache / (b + ".json")).read_bytes())
    for b, _ in BOOK_FILES[:-1]
}
evidence = []
duplicate = defaultdict(list)


def refs(x):
    return (
        set(
            re.findall(
                r"\b[A-Z]+_(?:CH\d+|M\d+|APP)_R\d+\b",
                " ".join(str(x[k]) for k in EXPECTED_KEYS),
            )
        )
        - data.keys()
    )


for i, x in data.items():
    b = x["book_id"]
    if refs(x):
        print("raw reference", i, refs(x))
    leaks = [k for k in EXPECTED_KEYS[:-1] if LEAK.search(str(x[k]))]
    duplicate[tuple(x[k] for k in EXPECTED_KEYS[5:13])].append(i)
    clean(x)
    assert not refs(x) and not any(LEAK.search(str(x[k])) for k in EXPECTED_KEYS[:-1])
    c = x["citation"]
    loc = []
    if b == "CARVER":
        source = code(c)
    else:
        loc = expand(b, c)
        pp = docs_text[b]
        assert loc and 0 < min(loc) <= max(loc) < len(pp), (i, c, loc)
        source = "\n".join(pp[n] for n in loc)
        assert source.strip(), i
    w = words(source)
    ns = numbers(source)
    unmatched = set()
    scores = []
    fields = {}
    for k in EXPECTED_KEYS[5:13] + ["formula_or_logic"]:
        v = x[k]
        if not v:
            continue
        a = words(v)
        match = sorted(w & a)
        absent = sorted(numbers(v) - ns)
        if a:
            scores.append(len(match) / len(a))
        unmatched.update(absent)
        fields[k] = dict(overlap=match, unmatched_numbers=absent)
    x["qa_status"] = (
        "scope_checked"
        if i in reviewed
        else "repo_anchors_checked"
        if b == "CARVER"
        else "citation_screened"
    )
    x["qa_review_numbers"] = sorted(unmatched)
    x["pdf_pages"] = loc
    evidence.append(
        dict(
            rule_id=i,
            book=b,
            status=x["qa_status"],
            pages=" ".join(map(str, loc)),
            coverage=round(sum(scores) / max(len(scores), 1), 3),
            numeric_review=" ".join(sorted(unmatched)),
            raw_leaks=" ".join(leaks),
            changes=len(x["qa_patches"]),
            errata=len(x["author_errata"]),
            citation=c,
        )
    )
    (cache / "fields").mkdir(exist_ok=True)
    (cache / "fields" / f"{i}.json").write_text(
        json.dumps(
            dict(rule=x, comparison=fields, evidence=source),
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf8",
    )
assert all(len(v) == 1 for v in duplicate.values())
print("dupes", [v for v in duplicate.values() if len(v) > 1])
print("carver", len(repo_files), counts)
print("leaks", sum(len(t["raw_leaks"].split()) for t in evidence))
for b, _ in BOOK_FILES:
    a = [t for t in evidence if t["book"] == b]
    print(
        b,
        len(a),
        sum(bool(t["changes"]) for t in a),
        sum(bool(t["numeric_review"]) for t in a),
        sum(bool(t["errata"]) for t in a),
        min(t["coverage"] for t in a),
    )


def save(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


save("audit/rules.json", evidence)
save(
    "audit/sources.json",
    dict(
        hashes=files,
        carver=subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        repo_files={f: sha(repo / f) for f in repo_files},
    ),
)
save(
    "master_rules.json",
    dict(
        rules=list(data.values()),
        conflicts=json.loads(Path("audit/conflicts.json").read_bytes()),
    ),
)
save(
    "audit/scopes.json",
    {
        i: {
            k: data[i][k]
            for k in (
                "citation",
                "book_id",
                "verified_scope",
                "codability",
                "fx_gold_fit",
                "qa_status",
                "rule_id",
            )
        }
        for i in sorted(reviewed)
    },
)
