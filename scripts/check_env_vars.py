#!/usr/bin/env python3
"""Verify that every environment variable referenced in src/ is documented in docs/env-vars.md.

Covers the four ways src/ reads env vars:
  1. direct literal calls:        getenv("P36_FOO")
  2. literals inside the call span (ternaries): getenv(cond ? "P36_A" : "P36_B")
  3. identifiers assigned from literals earlier in the same file:
         const char *name = cond ? "P36_A" : "P36_B"; ... getenv(name)
  4. snprintf-constructed names (src/vulkan/p36_vk_acc.h builds "P36_VK_ACC_%s"
     from the p36_vk_acc_tab[] keys and passes the buffer to getenv())
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ENV_FUNCS = (
    "getenv",
    "p36_vk_env_on",
    "p36_vk_env_default_on",
    "p36_parse_env_u32",
    "p36_vk_env_gib",
    "q4p_env_ms",
    "p36_config_env_pos_int",
)

ENV_CALL_RE = re.compile(
    r"\b(?:" + "|".join(ENV_FUNCS) + r')\s*\(\s*"([A-Za-z0-9_]+)"'
)
# Argument span of an env-reading call (no nested parens); used to catch
# ternary/conditional literal arguments and bare-identifier arguments.
ENV_CALL_SPAN_RE = re.compile(
    r"\b(?:" + "|".join(ENV_FUNCS) + r")\s*\(([^()]{0,200})\)"
)
LITERAL_RE = re.compile(r'"([A-Za-z0-9_]+)"')
# Env-var-shaped literal: all-caps snake case (P36_*, INKLING2_*, Q4P_*, ...).
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")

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


def add_ref(refs: dict[str, list[str]], name: str, loc: str) -> None:
    if is_ignored_os_var(name):
        return
    refs.setdefault(name, []).append(loc)


def scan_file(refs: dict[str, list[str]], fpath: Path, text: str) -> None:
    rel = fpath.as_posix()

    def loc_of(pos: int) -> str:
        return f"{rel}:{text.count(chr(10), 0, pos) + 1}"

    # (1) direct literal calls
    for m in ENV_CALL_RE.finditer(text):
        add_ref(refs, m.group(1), loc_of(m.start()))

    # (2)+(3) call spans: ternary literals, and leading identifiers resolved
    # against literal assignments earlier in the SAME function
    for m in ENV_CALL_SPAN_RE.finditer(text):
        span = m.group(1)
        lits = [lit for lit in LITERAL_RE.findall(span) if ENV_NAME_RE.match(lit)]
        for lit in lits:
            add_ref(refs, lit, loc_of(m.start()))
        if lits:
            continue  # literals already captured directly from the span
        ident_m = re.match(r"\s*([A-Za-z_]\w*)", span)
        if not ident_m:
            continue
        ident = ident_m.group(1)
        # e.g. const char *name = cond ? "P36_A" : "P36_B"; ... getenv(name)
        # Scope to the enclosing function (functions end with "}" at column 0)
        # so same-named locals in other functions cannot leak in.
        fn_start = text.rfind("\n}\n", 0, m.start())
        fn_start = fn_start + 3 if fn_start >= 0 else 0
        assign_re = re.compile(
            r"\b" + re.escape(ident) + r"\s*=(?!=)\s*([^;]{0,300});"
        )
        for am in assign_re.finditer(text, fn_start, m.start()):
            for lit in LITERAL_RE.findall(am.group(1)):
                if ENV_NAME_RE.match(lit):
                    add_ref(refs, lit, loc_of(am.start()))


def scan_constructed(refs: dict[str, list[str]], src_dir: Path) -> None:
    """(4) snprintf-constructed env names (p36_vk_acc.h: "P36_VK_ACC_%s" + table keys)."""
    acc = src_dir / "vulkan" / "p36_vk_acc.h"
    if not acc.is_file():
        return
    text = acc.read_text(encoding="utf-8", errors="replace")
    fmt = re.search(r'snprintf\([^,]+,[^,]+,\s*"([A-Z0-9_]+)%s"', text)
    tab = re.search(r"p36_vk_acc_tab\[\]\s*=\s*\{(.*?)\n\};", text, re.S)
    if not fmt or not tab:
        return
    prefix = fmt.group(1)
    for key in re.findall(r'\{\s*"([A-Z0-9_]+)"\s*,\s*P36_ACC_', tab.group(1)):
        add_ref(refs, prefix + key, "src/vulkan/p36_vk_acc.h (snprintf-constructed)")


def scan_src(src_dir: Path) -> dict[str, list[str]]:
    refs: dict[str, list[str]] = {}
    for root, _, files in os.walk(src_dir):
        for fname in sorted(files):
            if not fname.endswith((".c", ".h", ".inc")):
                continue
            fpath = Path(root) / fname
            text = fpath.read_text(encoding="utf-8", errors="replace")
            scan_file(refs, fpath, text)
    scan_constructed(refs, src_dir)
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
