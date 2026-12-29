"""Compact reference of the SiNND standard library: one line per op/layer signature.

Usage: python -I scripts/kb_std.py [regex]

Prints `file:line  signature  # first docstring line` for every `op`/`layer` of
crates/sinnd/std/{core,nn}.sinnd (and the decomposition layers with -d), so a session does not
have to read the std sources or the spec appendix to learn names, hyper-parameters and defaults.
The optional regex filters by signature (case-insensitive), e.g. `Pool|Resize` or `keep`.
"""
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crates", "sinnd", "std")


def signatures(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if re.match(r"(pub )?(op|layer|model) ", line):
            start = i
            header = line.strip()
            while not header.rstrip().endswith("{") and i + 1 < len(lines):
                i += 1
                header += " " + lines[i].strip()
            header = re.sub(r"\s+", " ", header.rstrip("{ ").strip())
            doc = ""
            if i + 1 < len(lines) and lines[i + 1].strip().startswith('"""'):
                doc = lines[i + 1].strip().strip('"').strip()
            yield start + 1, header, doc
        i += 1


def main():
    args = [a for a in sys.argv[1:] if a != "-d"]
    files = ["core.sinnd", "nn.sinnd"]
    if "-d" in sys.argv:
        decomp = os.path.join(ROOT, "decomp")
        files += ["decomp/" + f for f in sorted(os.listdir(decomp))]
    pattern = re.compile(args[0], re.I) if args else None
    for name in files:
        for line, header, doc in signatures(os.path.join(ROOT, name)):
            if pattern and not pattern.search(header + " " + doc):
                continue
            text = f"{name}:{line}  {header}"
            if doc:
                text += f"  # {doc[:100]}"
            sys.stdout.buffer.write((text + "\n").encode("utf-8"))


main()
