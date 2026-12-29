"""Prints reference source code without comments, docstrings, blank lines and logging.

Usage:
  python -I scripts/kb_src.py <file.py> --outline        classes and functions with line numbers
  python -I scripts/kb_src.py <file.py> [name...]         whole file, or only the named classes or
                                                         functions (`Class` or `Class.method`)
  python -I scripts/kb_src.py <file> --grep <regex>       non-Python files (cfg, yaml, prototxt):
                                                         comment-free lines matching regex

Reading official code this way instead of `sed -n a,bp` slices roughly halves what a session has
to read, and one call with the right names replaces several exploratory slices.
"""
import ast
import re
import sys

NOISE = re.compile(r"^\s*(logger\.|logging\.|warnings\.warn|print\(|assert .*, f?['\"])")


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]


def find(tree, dotted):
    parts = dotted.split(".")
    nodes = [tree]
    for part in parts:
        nodes = [child for node in nodes for child in ast.iter_child_nodes(node)
                 if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                 and child.name == part]
    return nodes


def emit(text):
    lines = [line for line in text.splitlines() if line.strip() and not NOISE.match(line)]
    sys.stdout.buffer.write(("\n".join(lines) + "\n").encode("utf-8"))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path, args = sys.argv[1], sys.argv[2:]
    source = open(path, encoding="utf-8-sig", errors="replace").read()
    if args[:1] == ["--grep"]:
        pattern = re.compile(args[1]) if len(args) > 1 else None
        for number, line in enumerate(source.splitlines(), 1):
            code = re.sub(r"\s*(#|//).*$", "", line)
            if code.strip() and (pattern is None or pattern.search(code)):
                print(f"{number}: {code}")
        return
    tree = ast.parse(source)
    if args[:1] == ["--outline"]:
        def walk(node, prefix):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    size = (child.end_lineno or child.lineno) - child.lineno + 1
                    print(f"{child.lineno:5} {prefix}{child.name} ({size} lines)")
                    if isinstance(child, ast.ClassDef):
                        walk(child, prefix + child.name + ".")
        walk(tree, "")
        return
    strip_docstrings(tree)
    if not args:
        emit(ast.unparse(tree))
        return
    for name in args:
        nodes = find(tree, name)
        if not nodes:
            print(f"# {name}: not found")
        for node in nodes:
            emit(f"# {name} (line {node.lineno})\n" + ast.unparse(node))


main()
