"""Citation gate (gate 6), scripted part: compare every bib entry that has a DOI with its Crossref
deposit, or DataCite for arXiv DOIs (title, year, volume, issue, pages, first author, author count). Entries without a DOI are
listed, not checked; they rest on 02_Literature/Reference_Verification_Log.md.

    .venv/bin/python -I 03_Code/check_refs_crossref.py 05_Paper/springer/refs.bib
"""
import re, json, sys, urllib.request, unicodedata, time
def fields(body):
    out, i = {}, 0
    for m in re.finditer(r"(\w+)\s*=\s*\{", body):
        if m.start() < i: continue
        d, j = 1, m.end()
        while d:
            d += {"{":1, "}":-1}.get(body[j], 0); j += 1
        out[m.group(1).lower()] = re.sub(r"\s+", " ", body[m.end():j-1]); i = j
    return out
def norm(s):
    s = re.sub(r"\\[\"'`^~c]\{?\\?(\w)\}?", r"\1", s or "")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())
assert norm(r"Fr\'ed\'eric") == "frederic" and fields("a={x{y}z}, b = {1}") == {"a": "x{y}z", "b": "1"}
ents = re.findall(r"@\w+\{(\w+),(.*?)\n\}", open(sys.argv[1]).read(), re.S)
for key, body in ents:
    f = fields(body); doi = f.get("doi")
    if not doi: print(key, "| no DOI |", f.get("note", "")[:50]); continue
    try:
        if doi.lower().startswith("10.48550/"):  # arXiv DOIs are DataCite's: map to Crossref's shape
            req = urllib.request.Request(f"https://api.datacite.org/dois/{doi}", headers={"User-Agent": "refcheck/1.0"})
            a = json.load(urllib.request.urlopen(req, timeout=30))["data"]["attributes"]
            m = {"title": [a["titles"][0]["title"]], "issued": {"date-parts": [[a["publicationYear"]]]},
                 "author": [{"family": c.get("familyName") or c["name"]} for c in a.get("creators", [])]}
        else:
            req = urllib.request.Request(f"https://api.crossref.org/works/{doi}", headers={"User-Agent": "refcheck/1.0"})
            m = json.load(urllib.request.urlopen(req, timeout=30))["message"]
    except Exception as e:
        print(key, "| FETCH FAIL |", str(e)[:60]); continue
    p = []
    ct = (m.get("title") or [""])[0]
    if norm(f.get("title")) != norm(ct): p.append("title: " + ct[:90])
    cy = {str(m[k]["date-parts"][0][0]) for k in ("published-print", "issued", "published-online", "published") if k in m}
    if f.get("year") not in cy: p.append(f"year {f.get('year')} vs {sorted(cy)}")
    for bk, ck in (("volume", "volume"), ("number", "issue")):
        if f.get(bk) and m.get(ck) and f[bk] != m[ck]: p.append(f"{bk} {f[bk]} vs {m[ck]}")
    bp = f.get("pages", "").replace("--", "-"); cp = m.get("page") or m.get("article-number") or ""
    if bp and cp and bp != cp: p.append(f"pages {bp} vs {cp}")
    if bp and not cp: p.append(f"pages {bp}, Crossref none")
    auth = [a.strip() for a in f.get("author", "").split(" and ")]
    fam = norm(auth[0].split(",")[0] if "," in auth[0] else auth[0].split()[-1])
    ca = m.get("author") or []
    cfam = norm(ca[0].get("family", "")) if ca else ""
    if cfam and fam not in cfam and cfam not in fam: p.append(f"first author {fam} vs {cfam}")
    if ca and len(auth) != len(ca): p.append(f"authors {len(auth)} vs {len(ca)}")
    print(key, "|", "OK" if not p else "CHECK", "|", "; ".join(p))
    time.sleep(0.2)
