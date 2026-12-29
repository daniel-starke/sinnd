"""Downloads the sources of a kb sheet once into a persistent cache and prints a short index.

Usage: python -I scripts/kb_fetch.py <slug> <source>...

<source> is one of
  1802.02611                         arXiv id: metadata (title, authors, v1 and latest dates)
                                     into <id>.meta, the PDF as text (pdftotext -layout) <id>.txt
  gh:owner/repo@ref/path/to/file.py  a file from GitHub (raw); ref is a branch, tag or commit
  gh:owner/repo@ref                  the repository's file list (tree.txt), to pick files from
  hf:org/model                       Hugging Face config.json and the safetensors index or header
                                     (tensor names and shapes, no weights)
  https://...                        any URL (saved under its last path segment)

Files land in kb-cache/<slug>/ (ignored by git, kept across sessions), so a later session
or a repeated check reads them locally instead of fetching again. The output is one line per file
(path, lines, bytes); read the files with grep/sed or `kb_src.py`, never whole.
"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HEADERS = {"User-Agent": "kb-fetch/1.0"}


def get(url, headers=None):
    request = urllib.request.Request(url, headers={**HEADERS, **(headers or {})})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def save(path, data):
    with open(path, "wb") as f:
        f.write(data)


def line_info(path):
    size = os.path.getsize(path)
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().count("\n")
    except OSError:
        lines = 0
    return f"{os.path.relpath(path, REPO)}  {lines} lines  {size} bytes"


def arxiv(directory, arxiv_id):
    meta_path = os.path.join(directory, f"{arxiv_id}.meta")
    if not os.path.exists(meta_path):
        xml = get(f"https://export.arxiv.org/api/query?id_list={arxiv_id}")
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entry = ET.fromstring(xml).find("a:entry", ns)
        title = " ".join(entry.findtext("a:title", "", ns).split())
        authors = [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)]
        latest = entry.findtext("a:id", "", ns).rsplit("/", 1)[-1]
        lines = [
            f"id: {arxiv_id}",
            f"title: {title}",
            f"authors: {', '.join(authors)}",
            f"v1: {entry.findtext('a:published', '', ns)[:10]}",
            f"latest: {latest} {entry.findtext('a:updated', '', ns)[:10]}",
            f"comment: {entry.findtext('{http://arxiv.org/schemas/atom}comment', '', ns)}",
            f"journal: {entry.findtext('{http://arxiv.org/schemas/atom}journal_ref', '', ns)}",
        ]
        save(meta_path, ("\n".join(lines) + "\n").encode("utf-8"))
    pdf_path = os.path.join(directory, f"{arxiv_id}.pdf")
    txt_path = os.path.join(directory, f"{arxiv_id}.txt")
    if not os.path.exists(txt_path):
        if not os.path.exists(pdf_path):
            save(pdf_path, get(f"https://arxiv.org/pdf/{arxiv_id}"))
        pdftotext = shutil.which("pdftotext") or "/ucrt64/bin/pdftotext"
        subprocess.run([pdftotext, "-layout", pdf_path, txt_path], check=True)
    print(open(meta_path, encoding="utf-8").read().splitlines()[1][:110])
    return [meta_path, txt_path]


def github(directory, spec):
    match = re.fullmatch(r"([^/@]+/[^/@]+)@([^/]+)(?:/(.+))?", spec)
    if not match:
        sys.exit(f"expected gh:owner/repo@ref[/path], got gh:{spec}")
    repo, ref, path = match.groups()
    if path is None:
        out = os.path.join(directory, repo.replace("/", "_") + "_tree.txt")
        if not os.path.exists(out):
            tree = json.loads(get(f"https://api.github.com/repos/{repo}/git/trees/{ref}?recursive=1"))
            files = [t["path"] for t in tree["tree"] if t["type"] == "blob"]
            save(out, ("\n".join(files) + "\n").encode("utf-8"))
        return [out]
    out = os.path.join(directory, repo.split("/")[1], path)
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        save(out, get(f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"))
    return [out]


def eval_shape(line):
    count = 1
    for dim in json.loads(line.split(" ", 2)[2]):
        count *= dim
    return count


def huggingface(directory, model):
    base = f"https://huggingface.co/{model}/resolve/main/"
    out_dir = os.path.join(directory, "hf_" + model.replace("/", "_"))
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for name in ("config.json", "model.safetensors.index.json"):
        out = os.path.join(out_dir, name)
        if not os.path.exists(out):
            try:
                save(out, get(base + name))
            except Exception as error:  # the index exists only for sharded checkpoints
                print(f"  {name}: {error}")
                continue
        written.append(out)
    shapes = os.path.join(out_dir, "tensors.txt")
    if not os.path.exists(shapes):
        index = os.path.join(out_dir, "model.safetensors.index.json")
        files = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(
            index) else ["model.safetensors"]
        lines = []
        for file in files:
            # the safetensors header (names, dtypes, shapes) via two range requests
            head = get(base + file, {"Range": "bytes=0-7"})
            size = struct.unpack("<Q", head[:8])[0]
            header = json.loads(get(base + file, {"Range": f"bytes=8-{7 + size}"}))
            for name, info in header.items():
                if name != "__metadata__":
                    lines.append(f"{name} {info['dtype']} {info['shape']}")
        total = sum(eval_shape(line) for line in lines)
        lines.append(f"# total {total} elements in {len(lines)} tensors")
        save(shapes, ("\n".join(lines) + "\n").encode("utf-8"))
    written.append(shapes)
    return written


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    slug = sys.argv[1]
    directory = os.path.join(REPO, "kb-cache", slug)
    os.makedirs(directory, exist_ok=True)
    for source in sys.argv[2:]:
        try:
            if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", source):
                paths = arxiv(directory, source)
            elif source.startswith("gh:"):
                paths = github(directory, source[3:])
            elif source.startswith("hf:"):
                paths = huggingface(directory, source[3:])
            else:
                out = os.path.join(directory, source.rstrip("/").rsplit("/", 1)[-1] or "index")
                if not os.path.exists(out):
                    save(out, get(source))
                paths = [out]
        except Exception as error:
            print(f"FAILED {source}: {error}")
            continue
        for path in paths:
            print(line_info(path))


main()
