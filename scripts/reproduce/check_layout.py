#!/usr/bin/env python3
"""Check Python syntax, local package imports and Bash syntax without datasets."""
import ast
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
errors = []
count = 0
for folder in ("src", "scripts", "tests", "experiments"):
    for path in (ROOT / folder).rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        count += 1
        if folder != "src":
            continue
        for node in ast.walk(tree):
            modules = ([node.module] if isinstance(node, ast.ImportFrom)
                       else [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                if module and module.startswith(("test.", "legacy.")):
                    errors.append(f"{path}: runtime imports historical code: {module}")
                if module and module.startswith("music_attribution."):
                    target = ROOT / "src" / module.replace(".", "/")
                    if not target.with_suffix(".py").exists() and not target.is_dir():
                        errors.append(f"{path}: missing package module: {module}")
    for path in (ROOT / folder).rglob("*.sh"):
        result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
        if result.returncode:
            errors.append(result.stderr)
if errors:
    raise SystemExit("\n".join(errors))
print(f"Checked {count} Python files, package boundaries, and all Bash scripts.")
