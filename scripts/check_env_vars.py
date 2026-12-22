#!/usr/bin/env python3
"""Verify that every environment variable referenced in src/ is documented in docs/env-vars.md."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ENV_CALL_RE = re.compile(
    r"\b(?:getenv|p36_vk_env_on|p36_vk_env_default_on|p36_parse_env_u32|p36_vk_env_gib|q4p_env_ms)"
    r'\s*\(\s*"([A-Za-z0-9_]+)"'
)

IGNORED_OS_VARS = frozenset({
    "HOME",
    "PATH",
    "TMPDIR",
    "TERM",
    "LANG",
    "USER",
    "LOGNAME",
    "NO_COLOR",
    "COLORTERM",
    "PAGER",
    "EDITOR",
    "VISUAL",
})


def is_ignored_os_var(name: str) -> bool:
    return name in IGNORED_OS_VARS or name.startswith("XDG_")


def scan_src(src_dir: Path) -> dict[str, list[str]]:
    refs: dict[str, list[str]] = {}
    for root, _, files in os.walk(src_dir):
        for fname in sorted(files):
            if not fname.endswith((".c", ".h", ".inc")):
                continue
            fpath = Path(root) / fname
            text = fpath.read_text(encoding="utf-8", errors="replace")
            for m in ENV_CALL_RE.finditer(text):
                name = m.group(1)
                if is_ignored_os_var(name):
                    continue
                line = text.count("\n", 0, m.start()) + 1
                refs.setdefault(name, []).append(f"{fpath.as_posix()}:{line}")
    return refs


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    doc_path = repo_root / "docs" / "env-vars.md"

    if not src_dir.is_dir() or not doc_path.is_file():
        print(
            f"check_env_vars: missing expected paths ({src_dir} / {doc_path})",
            file=sys.stderr,
        )
        return 2

    doc_text = doc_path.read_text(encoding="utf-8")
    documented = set(re.findall(r"`([A-Za-z0-9_]+)`", doc_text))
    refs = scan_src(src_dir)

    missing = [(name, locs) for name, locs in sorted(refs.items()) if name not in documented]
    if missing:
        print(
            f"ERROR: {len(missing)} undocumented environment variable(s) found in src/ "
            f"(missing from {doc_path.relative_to(repo_root)}):",
            file=sys.stderr,
        )
        for name, locs in missing:
            sample = ", ".join(locs[:3])
            extra = f" (+{len(locs) - 3} more)" if len(locs) > 3 else ""
            print(f"  - {name}: {sample}{extra}", file=sys.stderr)
        print(
            "Add each variable to docs/env-vars.md (with default, effect, and source).",
            file=sys.stderr,
        )
        return 1

    print(f"check_env_vars: ok ({len(refs)} env vars documented in docs/env-vars.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
