#!/usr/bin/env python3
"""Model-backed check: p36 text tokenization must equal the Hugging Face tokenizer exactly.

Covers the Qwen pre-tokenizer ported from HOT ROD (OVERLKD Studio, commit 01e4884).  Builds a corpus of known
cases, tracked source files and random text from every Unicode plane, tokenizes each file with
`p36 --dump-tokens` and with tokenizer.json (the `tokenizers` package), and fails on any difference.
Added tokens such as <think> are broken up first: --dump-tokens tokenizes the text as written, HF would match them.

  python3 tests/check_qwen_pretokenizer.py MODEL TOKENIZER_JSON [--p36 ./p36] [--files 220] [--random 120]

MODEL is a BCQ Qwen4 directory or a qwen35 GGUF; TOKENIZER_JSON is e.g. MODEL/tokenizer.json of a BCQ pack.
"""
import argparse, json, os, random, subprocess, sys, tempfile

KNOWN = ["}\n/** doc */", "def f():\n\treturn 'it''s'", "¿Qué tal? ½ ²", "x = obj._name + a .name;",
         "price 1234 and  56", "a\u200bb", "line\r\nnext \r\n\r\n  x"]
PLANES = [(0x20, 0x7e), (0xa0, 0x2ff), (0x300, 0x36f), (0x370, 0x3ff), (0x400, 0x52f), (0x590, 0x6ff),
          (0x900, 0xdff), (0xe00, 0xeff), (0x1100, 0x11ff), (0x2000, 0x206f), (0x2070, 0x22ff), (0x2460, 0x27bf),
          (0x3000, 0x30ff), (0x4e00, 0x9fff), (0xac00, 0xd7a3), (0xff00, 0xffef), (0x1d400, 0x1d7ff),
          (0x1f300, 0x1faff), (0x20000, 0x2a6df), (0x10000, 0x1013f)]
BITS = [" ", "  ", "\t", "\n", "\r\n", " \n", "\n\n", "\t\t", "'s", "'LL", "'re", "//", "/**", "*/", "_x",
        "._name", "()", "{}", "->", "::", '"', "'"]


def corpus(n_files, n_random, added):
    rnd = random.Random(7)
    texts = list(KNOWN)
    files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    exts = {".c", ".h", ".inc", ".py", ".md", ".sh", ".comp", ".json", ".txt", ".jinja"}
    cand = sorted(f for f in files if os.path.splitext(f)[1] in exts and os.path.getsize(f) < 60000)
    rnd.shuffle(cand)
    for f in cand[:n_files]:
        try:
            texts.append(open(f, encoding="utf-8", newline="").read()[:20000])
        except (UnicodeDecodeError, OSError):
            pass
    for _ in range(n_random):
        parts = []
        for _ in range(400):
            r = rnd.random()
            if r < 0.25:
                parts.append(rnd.choice(BITS))
            elif r < 0.35:
                parts.append(str(rnd.randint(0, 99999)))
            else:
                a, b = rnd.choice(PLANES)
                parts.append("".join(chr(rnd.randint(a, b)) for _ in range(rnd.randint(1, 6))))
        texts.append("".join(c for c in "".join(parts) if not 0xD800 <= ord(c) <= 0xDFFF))
    out = []
    for s in texts:
        for a in added:
            s = s.replace(a, a[0] + " " + a[1:])
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tokenizer_json")
    ap.add_argument("--p36", default="./p36")
    ap.add_argument("--files", type=int, default=220)
    ap.add_argument("--random", type=int, default=120)
    a = ap.parse_args()
    import tokenizers
    tk = tokenizers.Tokenizer.from_file(a.tokenizer_json)
    added = sorted((t["content"] for t in json.load(open(a.tokenizer_json))["added_tokens"]), key=len, reverse=True)
    texts = corpus(a.files, a.random, added)
    bad = ntok = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "prompt.txt")
        for i, s in enumerate(texts):
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(s)
            run = subprocess.run([a.p36, "-m", a.model, "--dump-tokens", "--prompt-file", path],
                                 capture_output=True, text=True, timeout=120)
            if run.returncode != 0 or not run.stdout:
                sys.exit(f"p36 failed on text {i}: {run.stderr[-500:]}")
            ours = json.loads(run.stdout.splitlines()[0])
            ref = tk.encode(s, add_special_tokens=False).ids
            ntok += len(ref)
            if ours != ref:
                bad += 1
                j = next((j for j, (x, y) in enumerate(zip(ours, ref)) if x != y), min(len(ours), len(ref)))
                print(f"DIFF text {i} {s[:40]!r}: p36 {[tk.id_to_token(t) for t in ours[max(0, j - 2):j + 3]]}"
                      f" hf {[tk.id_to_token(t) for t in ref[max(0, j - 2):j + 3]]}")
    print(f"{len(texts) - bad}/{len(texts)} texts match ({ntok} tokens)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
