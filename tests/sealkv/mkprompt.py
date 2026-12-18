#!/usr/bin/env python3
"""Needle prompt from repo markdown: mkprompt.py REPO TARGET_CHARS OUT.
Filler = distinct .md files (sorted, deduped), needle at 40% depth, question at the end."""
import hashlib, pathlib, sys

repo, target, out = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
NEEDLE = ("\n\nImportant note for the archivist: the vault access phrase is "
          "VIOLET-58213-HARBOR. Keep it exactly as written.\n\n")
Q = ("\n\n---\nTwo tasks. First, write the vault access phrase from the note for the "
     "archivist, exactly as written. Then, in about 150 words, summarize what the "
     "documents above are about.")
seen, parts, n = set(), [], 0
for p in sorted(repo.rglob("*.md")):
    s = str(p)
    if "/.git/" in s or "node_modules" in s or "/.claude/" in s or "/.agents/" in s:
        continue
    t = p.read_text(errors="ignore")
    h = hashlib.sha1(t.encode()).digest()
    if len(t) < 1000 or h in seen or "VIOLET" in t:
        continue
    seen.add(h)
    parts.append(f"\n\n## File: {p.relative_to(repo)}\n\n{t}")
    n += len(parts[-1])
    if n >= target:
        break
body = "".join(parts)[:target]
cut = int(len(body) * 0.4)
cut = body.find("\n\n", cut) if body.find("\n\n", cut) > 0 else cut
pathlib.Path(out).write_text(body[:cut] + NEEDLE + body[cut:] + Q)
print(out, len(body), "chars, needle at char", cut)
