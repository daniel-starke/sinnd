"""Checks model sheets of kb/ for wrong references, stale notes and block idioms.

Usage: python -I scripts/kb_lint.py [--no-export] [--offline] <slug>... | --all

For every sheet it checks
  - references: every arXiv id exists and its title is in the sheet; date and authors of the front
    matter agree with the original paper if the first reference is on arXiv
  - links to other sheets and their headings, and the line of the sheet in kb/README.md
  - local paths in the text, training costs in the front matter key `compute`
  - block: idioms of doc/model-sheet.md, constructs that std has as an op
  - notes: std ops and local layers of the block are listed, and no others
  - export: every model exports, without cast warnings, and its parameter count is in the sheet
    (needs the release binaries and the Python package `onnx`; --no-export skips it)

--all also checks that the index lists every sheet once, in its section and in order of publication.
arXiv metadata is kept in kb-cache/arxiv.json; --offline uses only what is there.

Findings are hints, not errors: fix each one or accept it knowingly. The exit code is 1 if there are any.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
KB = os.path.join(REPO, "kb")
BIN = os.path.join(REPO, "target", "release")
ARXIV_CACHE = os.path.join(REPO, "kb-cache", "arxiv.json")
BLOCK = re.compile(r"```sinnd\n(.*?)```", re.S)
ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}|[a-z-]+/\d{7})|arXiv:(\d{4}\.\d{4,5})")
INDEX_LINE = re.compile(r"- \[.+?\]\(([a-z0-9-]+)\.md\) \((\d{4})\): .+")

IDIOMS = [
    (r"\bPermute\(", "`Permute`: use `Rearrange` or `'`"),
    (r"Reshape\(\s*Rearrange\(|Rearrange\(\s*Reshape\(", "`Reshape`/`Rearrange` chain: one `Rearrange` with groups"),
    (r"\bMatMul\(", "`MatMul(a, b)`: write `a * b`"),
    (r"CumSum\(\s*ones\(", "`CumSum(ones(..))` as positions: use `arange(T, step=1.0)` (integers divide without remainder in ONNX)"),
    (r"Unsqueeze\((?:Sum|Mean|Max|Min)\([^()]*axes=\(?(-?\d+),?\)?\), axis=\1\)", "`Unsqueeze` of a reduction: `keepdims=true`"),
    (r"\bConv\([^\n]*(?:kernel=3, pad=1|kernel=5, pad=2|kernel=7, pad=3)\b", "numeric same padding: `pad=:same`"),
    (r"\bConv\(Pad\([^\n]*pads=\(0, 0, [^,()]+, 0, 0, 0\)(?![^\n]*mode=)", "`Pad` with zeros before `Conv`: `pad=(left, right)`"),
    # not in calls without inputs: `Layer(; rows)` would be a layer value
    (r"\((?!\w+=)[^()\n]*\b(\w+)=\1\b(?=\s*[,)])", "unpunned argument `name=name`"),
]
STD_OPS = [
    (r"tanh\(Softplus", "std has `Mish`"),
    (r"1\.702", "std has `QuickGELU`"),
    (r"\b(\w+) \./ sqrt\(Sum\(\1 \.\* \1\b", "std has `L2Normalize`"),
    (r"(?:LSTM|GRU)\(Gather\(", "std RNN, GRU and LSTM have `direction`"),
    (r"\blayer RelativeShift\b", "std has `RelativeShift`"),
    (r"ScatterND\([^\n]*:(?:add|max)", "segment reduction? std has `SegmentReduce` and `SegmentSoftmax`"),
    (r"\blayer SeriesDecomp", "std has `SeriesDecomposition`"),
    (r"Mean\((?:\((\w+ \.- \w+)\) \.\* \(\1\)|(center\w*) \.\* \2)[,;] ?axes=-1",
     "layer norm? std has `LayerNorm` without scale or bias"),
]


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n")


def slugs_of_kb():
    return sorted(f[:-3] for f in os.listdir(KB) if f.endswith(".md") and f != "README.md")


def front_matter(text, key):
    found = re.search(rf"^{key}: *(.*)$", text.split("---")[1], re.M)
    return found.group(1).strip() if found else ""


def norm(s):
    s = unicodedata.normalize("NFKD", s.replace("ø", "o").replace("ı", "i").replace("ł", "l").replace("Ł", "L"))
    return re.sub(r"[^a-z0-9]", "", s.encode("ascii", "ignore").decode().lower())


def arxiv_ids(text):
    return list(dict.fromkeys(a or b for a, b in ARXIV_ID.findall(text)))


def load_arxiv(ids, offline):
    """Metadata of the arXiv ids from the cache, else from the API in few sequential requests."""
    try:
        cache = json.loads(read(ARXIV_CACHE))
    except (OSError, ValueError):
        cache = {}
    todo = [] if offline else [i for i in dict.fromkeys(ids) if i not in cache]
    atom = "{http://www.w3.org/2005/Atom}"
    for k in range(0, len(todo), 100):
        if k:
            time.sleep(3)
        url = "https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(todo[k:k + 100])
        request = urllib.request.Request(url, headers={"User-Agent": "kb-lint/1.0"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    body = response.read()
                break
            except OSError as error:  # HTTP 429 and time-outs
                if attempt == 3:
                    sys.exit(f"arXiv API: {error}; run again later or with --offline")
                time.sleep(5 * (attempt + 1))
        for entry in ET.fromstring(body).iter(atom + "entry"):
            found = re.search(r"abs/(.+?)(v\d+)?$", entry.findtext(atom + "id", ""))
            if found:
                cache[found.group(1)] = {
                    "title": " ".join(entry.findtext(atom + "title", "").split()),
                    "date": entry.findtext(atom + "published", "")[:10],
                    "authors": [a.findtext(atom + "name", "") for a in entry.iter(atom + "author")]}
        os.makedirs(os.path.dirname(ARXIV_CACHE), exist_ok=True)
        with open(ARXIV_CACHE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(cache, f)
    return cache


def check_references(text, meta, offline):
    found = []
    plain = norm(text)
    for i in arxiv_ids(text):
        if i not in meta:
            found.append(f"arXiv {i} is not in the cache" if offline else f"arXiv {i} does not exist")
        elif norm(meta[i]["title"]) not in plain:
            found.append(f"arXiv {i} is \"{meta[i]['title']}\" ({meta[i]['authors'][0]}); "
                         "this title is not in the sheet")
    references = text[text.rfind("## References"):]
    first = arxiv_ids(re.split(r"\n- ", references + "\n- ")[1])  # the original paper
    if first and first[0] in meta:
        paper = meta[first[0]]
        if not paper["date"].startswith(front_matter(text, "published")):
            found.append(f"`published` {front_matter(text, 'published')}; arXiv {first[0]} v1 {paper['date']}")
        names = [n for n in front_matter(text, "authors").strip("[]").split(", ") if n != "et al."]
        authors = [a for a in paper["authors"] if norm(a)][:5]  # collaborations add an author ":"
        if [norm(n) for n in names] != [norm(a) for a in authors]:
            found.append(f"`authors` {', '.join(names)}; arXiv {first[0]}: {', '.join(authors)}")
    return found


def anchors(text):
    return {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"^#+ (.*)$", text, re.M)}


def check_text(slug, text, prose):
    found = []
    for m in re.finditer(r"kb-(?:cache|review)|/tmp/|\btarget/|\b[A-Z]:[\\/]", prose):
        found.append(f"local path `{m.group(0)}`")
    if re.search(r"^compute:\n(?:  .*\n)*?  .*train", text, re.M):
        found.append("front matter `compute` holds a training cost (inference only)")
    for link, anchor in sorted(set(re.findall(r"\]\(([\w./-]+\.md)?(?:#([\w-]+))?\)", prose))):
        path = os.path.normpath(os.path.join(KB, link or slug + ".md"))
        if not os.path.exists(path):
            found.append(f"link to `{link}`, which does not exist")
        elif anchor and anchor not in anchors(read(path)):
            found.append(f"link to `{link}#{anchor}`, which has no such heading")
    if f"]({slug}.md)" not in read(os.path.join(KB, "README.md")):
        found.append("not in kb/README.md")
    return found


def check_block(code):
    return [f"block {n}x: {message}" for pattern, message in IDIOMS + STD_OPS
            if (n := len(re.findall(pattern, code, re.M)))]


def check_notes(code, notes):
    found, std = [], {"Rearrange"}
    for name in ("core.sinnd", "nn.sinnd"):
        std |= set(re.findall(r"^(?:op|layer) (\w+)", read(os.path.join(REPO, "crates/sinnd/std", name)), re.M))
    local = set(re.findall(r"^layer (\w+)", code, re.M))
    bare = re.sub(r'""".*?"""|#[^\n]*', "", code, flags=re.S)
    used = {w for pair in re.findall(r"\b([A-Z]\w+)\b(?=\()|=\s*([A-Z]\w+)\b", bare) for w in pair if w} & std - local
    bullet = re.search(r"\*\*Std ops:?\*\*:?(.*?)(?=\n- \*\*|\Z)", notes, re.S)
    if bullet:
        listed = set(re.findall(r"`([A-Z]\w+)`", bullet.group(1))) & std
        plain = re.sub(r"\([^()]*\)", "", bullet.group(1))  # "`MLP` (exact `GELU`)" explains
        if used - listed:
            found.append("notes: std ops used but not listed: " + ", ".join(sorted(used - listed)))
        unused = {name for name in listed - used - {"MatMul"} if f"`{name}`" in plain}  # `*` is a MatMul
        if unused:
            found.append("notes: std ops listed but not used: " + ", ".join(sorted(unused)))
    else:
        found.append("notes: no `Std ops` bullet")
    unnamed = {name for name in local if f"`{name}`" not in notes}
    if unnamed:
        found.append("notes: local layers not named: " + ", ".join(sorted(unnamed)))
    return found


def export_parameters(path, model, code):
    """(error, number of cast warnings, parameters without `state`) of one model, any size."""
    import onnx
    target = f"{path}.{model}.onnx"
    exe = os.path.join(BIN, "sinnd-onnx" + (".exe" if os.name == "nt" else ""))
    r = subprocess.run([exe, path, "-o", target, "-m", model, "--weights", "inputs"],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        return (r.stderr.strip().splitlines() or ["no message"])[0][-200:], 0, 0
    header = code[code.index("model " + model):]
    header = header[:header.find("{\n")]
    total = 0
    for i in onnx.load(target, load_external_data=False).graph.input:
        is_model_input = not re.search(r"[./]", i.name) and re.search(rf"\b{re.escape(i.name)}\b\s*:", header)
        if is_model_input or i.name.endswith((".mean", ".var")):
            continue
        count = 1
        for d in i.type.tensor_type.shape.dim:
            count *= d.dim_value
        total += count
    return None, r.stderr.count("W0004"), total


def check_export(code, text):
    prose = text.replace(code, "")
    found, stated = [], {re.sub(r"[,\s]", "", n) for n in re.findall(r"\d[\d,]*\d|\d", text)}
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "block.sinnd")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(code)
        for model in re.findall(r"^model (\w+)", code, re.M):
            error, casts, total = export_parameters(path, model, code)
            if error:
                found.append(f"{model}: export fails: {error}")
            if casts and not re.search(r"\bcast\b|W0004|promoted", prose):
                found.append(f"{model}: {casts} cast warnings (W0004) on export")
            if total and str(total) not in stated:
                found.append(f"{model}: {total:,} exported parameters (without `state`), not stated in the sheet")
    return found


def lint(slug, meta, export, offline):
    text = read(os.path.join(KB, slug + ".md"))
    blocks = BLOCK.findall(text)
    if len(blocks) != 1:
        return ["the sheet needs exactly one ```sinnd block"]
    code = blocks[0]
    prose = text.replace(code, "")
    notes = prose[prose.find("## SiNND"):prose.find("## References")]
    return (check_references(text, meta, offline) + check_text(slug, text, prose) + check_block(code)
            + check_notes(code, notes) + (check_export(code, text) if export else []))


def check_index(slugs):
    found, section, seen, latest = [], None, set(), ""
    for line in read(os.path.join(KB, "README.md")).split("\n"):
        if line.startswith("### "):
            section, latest = line[4:], ""
        entry = INDEX_LINE.fullmatch(line)
        if not entry:
            if section and line.startswith("- ["):
                found.append(f"malformed line: {line[:80]}")
            continue
        slug, year = entry.groups()
        if slug in seen:
            found.append(f"`{slug}` is listed twice")
        seen.add(slug)
        if slug not in slugs:
            found.append(f"`{slug}` has no sheet")
            continue
        text = read(os.path.join(KB, slug + ".md"))
        published = front_matter(text, "published")
        if front_matter(text, "field") != section:
            found.append(f"`{slug}` is in {section}, its field is {front_matter(text, 'field')}")
        if not published.startswith(year):
            found.append(f"`{slug}` has the year {year}, published {published}")
        if published < latest:
            found.append(f"`{slug}` ({published}) comes after a sheet of {latest}")
        latest = max(latest, published)
    return found + [f"`{s}` is missing" for s in slugs if s not in seen]


def main():
    args = sys.argv[1:]
    options = {a for a in args if a.startswith("-")}
    slugs = [a for a in args if not a.startswith("-")]
    known = slugs_of_kb()
    if options - {"--all", "--no-export", "--offline"} or bool(slugs) == ("--all" in options):
        sys.exit(__doc__)
    if unknown := [s for s in slugs if s not in known]:
        sys.exit("no such sheet: " + ", ".join(unknown))
    export, offline = "--no-export" not in options, "--offline" in options
    if export:
        try:
            import onnx  # noqa: F401
        except ImportError:
            sys.exit("the export check needs the Python package `onnx`; use --no-export to skip it")
    reports = [("kb/README.md", check_index(known))] if "--all" in options else []
    slugs = slugs or known
    meta = load_arxiv([i for s in slugs for i in arxiv_ids(read(os.path.join(KB, s + ".md")))], offline)
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        reports += zip(slugs, pool.map(lambda s: lint(s, meta, export, offline), slugs))
    for name, found in reports:
        if found or "--all" not in options:
            print(f"== {name}: {len(found)} findings")
        for f in found:
            print("   - " + f)
    if "--all" in options:
        print(f"{len(slugs)} sheets, {sum(bool(f) for _, f in reports)} with findings")
    sys.exit(1 if any(found for _, found in reports) else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
