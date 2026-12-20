"""Compare explicit cutoffs with evidence. Render a private offline review index."""

import json, re, unicodedata
from pathlib import Path
from collections import Counter
from decimal import Decimal

root = Path("private")
rows = []
review = []


def words(s):
    return set(re.findall("[a-z]{4,}", s.lower())) - set(
        "with this that from their they will which into when other then have trading trade only entry close chart price over".split()
    )


def norm(s):
    s = unicodedata.normalize("NFKC", s).replace("-\n", "").replace("−", "-")
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", " ".join(s.split()))


def numeric(s):
    return {Decimal(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", s)}


threshold = re.compile(
    r"(?:>=?|<=?|[≥≤]|above|below|at least|at most|more than|less than|minimum|maximum|exceeds?|under|over|greater than|within)\s*(?:[~$+\x60* -]+)?(\d+(?:\.\d+)?)(\s*%)?",
    re.I,
)
for f in sorted((root / "fields").glob("*.json")):
    item = json.loads(f.read_bytes())
    rule = item["rule"]
    source = norm(item["evidence"])
    numbers = numeric(source)
    pieces = [(s, words(s)) for s in re.split(r"(?<=[.!?]) (?=[A-Z0-9])", source)]
    panels = []
    for k in [
        "market_regime_filter",
        "entry_trigger",
        "invalidation_stop_loss",
        "take_profit_or_trail",
        "formula_or_logic",
        "position_sizing_math",
        "chart_visual_details",
        "exceptions_and_warnings",
    ]:
        claim = rule[k]
        if not claim:
            continue
        claim = norm(claim)
        for m in threshold.finditer(claim):
            num = Decimal(m[1])
            status = (
                "literal"
                if num in numbers
                else "possible scale"
                if (num < 1 and num * 100 in numbers)
                or (num <= 100 and num / 100 in numbers)
                else "inspect"
            )
            rows.append(
                [
                    rule["rule_id"],
                    k,
                    m[1] + ("%" if m[2] else ""),
                    status,
                    rule["citation"],
                ]
            )
        a = words(claim)

        def score(t):
            s, b = t
            return len(a & b) / max(1, (len(a) * len(b)) ** 0.5)

        top = sorted(pieces, key=score, reverse=True)[:2]
        panels.append([k, claim, " […] ".join(s[:850] for s, b in top if a & b)])
    review.append(
        dict(
            id=rule["rule_id"],
            citation=rule["citation"],
            status=rule["qa_status"],
            scope=rule["verified_scope"],
            pages=rule["pdf_pages"],
            patches=rule["qa_patches"] + rule["author_errata"],
            fields=panels,
        )
    )
assert len(review) == 574
keys = ["rule_id", "field", "comparison_value", "evidence_token", "citation"]
Path("audit/thresholds.json").write_text(
    json.dumps([dict(zip(keys, row, strict=True)) for row in rows], indent=2, ensure_ascii=False) + "\n",
    encoding="utf8",
)
print(Counter(x[3] for x in rows), len(set(x[0] for x in rows if x[3] == "inspect")))
template = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Alpha X | Evidence review</title>
<style>
body{font:16px/1.55 system-ui;margin:auto;background:#0a1522;color:#dce8f7;max-width:1320px;padding:25px}h1,h2{line-height:1.15}h2{color:#66dfc2}input,select,button{padding:12px;border:1px solid #476381;background:#12263e;color:white;font:inherit;border-radius:6px;margin:3px}select{max-width:95%}button{cursor:pointer}small{color:#abc3de}article{margin:14px 0;display:grid;grid-template-columns:1fr 1fr;gap:24px;padding:18px;background:#101e30;overflow-wrap:anywhere}strong{color:#91bff9}a{color:#6ce9cb}header{color:#f8c676}@media(max-width:750px){article{display:block}}
</style>
<h1>Alpha X <small> / Evidence review</small></h1>
<p>Search by rule ID or topic. The left column shows the extraction. The right shows passages ranked by shared terms. Check meaning, values and exceptions in the source. Only the explicitly listed scope is approved for scanner use.</p>
<input id="query" placeholder="Search 574 rules"><select id="items"></select><button id="prev">Previous</button><button id="next">Next</button><span id="count"></span><main></main>
<script>
const records=DATA;
const el=id=>document.getElementById(id), list=el('items'), main=document.querySelector('main');
function add(parent,tag,t){let n=document.createElement(tag);n.textContent=t;parent.append(n);return n}
function paint(){
main.replaceChildren();
let x=records[list.value];if(!x)return;
add(main,'h2',x.id+'  •  '+x.status);add(main,'p',x.citation);
add(main,'header',x.scope||'Research only. No runtime approval.');
if(x.pages.length)add(main,'small','PDF pages '+x.pages.join(', '));
for(let p of x.patches)add(main,'p',p);
let a=add(main,'p','');let link=add(a,'a','Open full comparison and source text');link.href='fields/'+x.id+'.json';
for(let [k,c,s] of x.fields){let row=add(main,'article','');let left=add(row,'section','');add(left,'strong',k.replaceAll('_',' '));add(left,'p',c);let right=add(row,'section','');add(right,'strong','Candidate evidence');add(right,'p',s||'Check the full source.');}
}
function filter(){list.replaceChildren();let q=el('query').value.toLowerCase();records.forEach((r,i)=>{if(JSON.stringify(r).toLowerCase().includes(q))list.add(new Option(r.id,i))});el('count').textContent=list.length+' results';if(!list.length){main.replaceChildren();return}paint()}
el('query').oninput=filter;list.onchange=paint;for(let [id,n] of [['prev',-1],['next',1]])el(id).onclick=()=>{if(list.length)list.selectedIndex=(list.selectedIndex+n+list.length)%list.length;paint()};filter()
</script></html>"""
(root / "review.html").write_text(
    template.replace(
        "records=DATA", "records=" + json.dumps(review).replace("<", "\\u003c")
    ),
    encoding="utf8",
)
