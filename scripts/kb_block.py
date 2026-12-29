"""Checks a kb SiNND block in one call and moves it between its working file and the sheet.

Usage:
  python -I scripts/kb_block.py <slug|file.sinnd> [options] [-- sinnd-onnx options]

<slug> means kb-cache/<slug>/<slug>.sinnd, the working copy of the block; it is extracted
from kb/<slug>.md when missing (or with --extract). Develop the block there, then --splice it
into the sheet instead of rewriting the sheet.

Options:
  --extract        copy the ```sinnd block of kb/<slug>.md into the working file (overwrites)
  --fix-format     replace the working file by its canonical formatting
  --export         export with `--weights zeros` and print parameter count (BatchNorm mean/var
                   excluded), parameters per top-level member, ONNX node count and op types
  --depth <n>      member path depth of the per-member counts (default 1)
  -D <n=v>         hyper-parameter (repeatable), passed to sinnd-check and sinnd-onnx
  --splice         write the working file into the ```sinnd block of kb/<slug>.md
  --graph          bless and show the diff of crates/sinnd/tests/kb/<Model>.graph (runs the kb test)

Without options it runs sinnd-check and the format comparison: the output is a few lines
(diagnostics, `format: ok` or the first lines of the diff, block line count).
"""
import collections
import difflib
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kb_verify as kv  # noqa: E402

REPO = kv.REPO
BLOCK = re.compile(r"```sinnd\n(.*?)```", re.S)


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", **kw)


def sheet_path(slug):
    return os.path.join(REPO, "kb", slug + ".md")


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        sys.exit(__doc__)
    target, args = args[0], args[1:]
    onnx_extra = []
    if "--" in args:
        onnx_extra = args[args.index("--") + 1:]
        args = args[: args.index("--")]
    defines = [a for i, a in enumerate(args) if i > 0 and args[i - 1] == "-D"]
    define_args = [x for d in defines for x in ("-D", d)]
    if target.endswith(".sinnd"):
        work = os.path.abspath(target)
        slug = os.path.splitext(os.path.basename(work))[0]
    else:
        slug = target
        work = os.path.join(REPO, "kb-cache", slug, slug + ".sinnd")
    sheet = sheet_path(slug)

    if "--extract" in args or not os.path.exists(work):
        if not os.path.exists(sheet):
            sys.exit(f"{work} and {sheet} missing")
        blocks = BLOCK.findall(open(sheet, encoding="utf-8").read())
        if len(blocks) != 1:
            sys.exit(f"{sheet}: {len(blocks)} sinnd blocks")
        os.makedirs(os.path.dirname(work), exist_ok=True)
        open(work, "w", encoding="utf-8", newline="\n").write(blocks[0])
        print(f"extracted {os.path.relpath(work, REPO)}")

    text = open(work, encoding="utf-8").read()
    check = run([kv.tool("sinnd-check"), *define_args, work])
    diagnostics = check.stderr.strip().splitlines()
    print(f"check: {'ok' if check.returncode == 0 else 'FAILED'}"
          f"{'' if not diagnostics else f' ({len(diagnostics)} lines)'}")
    for line in diagnostics[:40]:
        print("  " + line)
    if len(diagnostics) > 40:
        print("  ...")

    formatted = run([kv.tool("sinnd-check"), "--format", work])
    if formatted.returncode == 0:
        if formatted.stdout == text:
            print("format: ok")
        elif "--fix-format" in args:
            open(work, "w", encoding="utf-8", newline="\n").write(formatted.stdout)
            text = formatted.stdout
            print("format: fixed")
        else:
            diff = list(difflib.unified_diff(text.splitlines(), formatted.stdout.splitlines(),
                                             "block", "formatted", n=0, lineterm=""))
            print(f"format: DIFFERS ({len(diff)} diff lines; --fix-format applies it)")
            for line in diff[2:22]:
                print("  " + line)
    print(f"block: {text.count(chr(10))} lines")

    if "--export" in args and check.returncode == 0:
        onnx_path = os.path.splitext(work)[0] + ".onnx"
        kv.export(work, onnx_path, extra=[*define_args, *onnx_extra])
        depth = int(args[args.index("--depth") + 1]) if "--depth" in args else 1
        print(f"parameters: {kv.param_count(onnx_path):,}")
        groups = kv.param_count_by_prefix(onnx_path, depth)
        for key, count in sorted(groups.items(), key=lambda kv_: -kv_[1])[:15]:
            print(f"  {count:>14,}  {key}")
        import onnx

        model = onnx.load(onnx_path, load_external_data=False)
        ops = collections.Counter(n.op_type for n in model.graph.node)
        print(f"onnx: {len(model.graph.node)} nodes, inputs "
              f"{[i.name for i in model.graph.input]}, outputs {[o.name for o in model.graph.output]}")
        print("  ops: " + ", ".join(f"{k} {v}" for k, v in ops.most_common(25)))

    if "--splice" in args:
        if check.returncode != 0:
            sys.exit("not spliced: the block has errors")
        content = open(sheet, encoding="utf-8").read()
        blocks = list(BLOCK.finditer(content))
        if len(blocks) != 1:
            sys.exit(f"{sheet}: {len(blocks)} sinnd blocks")
        match = blocks[0]
        content = content[: match.start(1)] + text + content[match.end(1):]
        open(sheet, "w", encoding="utf-8", newline="\n").write(content)
        print(f"spliced into {os.path.relpath(sheet, REPO)}")

    if "--graph" in args:
        env = dict(os.environ, SINND_BLESS="1")
        result = run(["cargo", "test", "-q", "--release", "-p", "sinnd", "--test", "kb_sheets"],
                     cwd=REPO, env=env)
        print("kb test: " + ("ok" if result.returncode == 0 else "FAILED"))
        if result.returncode != 0:
            print("\n".join((result.stdout + result.stderr).splitlines()[-30:]))
        status = run(["git", "status", "--short", "crates/sinnd/tests/kb"], cwd=REPO)
        print(status.stdout.rstrip() or "  graph dumps unchanged")


main()
