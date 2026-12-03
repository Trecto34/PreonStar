#!/usr/bin/env python3
"""Long-context needle retrieval harness for p36.

Why this exists
---------------
The earlier long-context checks were assembled by hand and produced two false
signals:

1. `tests/long_context_story_prompt.txt` is a *pre-rendered chat prompt*: it
   already contains `<|im_start|>system ... <|im_start|>user`. Repeating it to
   reach a length embeds several fake conversation turns, and the model answers
   by restarting the conversation instead of answering the question. That looked
   like a memory or KV-quantization failure and was neither.
2. `-n 128` truncated thinking models mid-answer (`... the passkey is ORION-`),
   which a substring check scores as a miss.

This harness therefore:

- builds one plain-text turn and refuses to emit control tokens;
- fills with *distinct* corpus text in seeded random order, and only falls back
  to order-3 Markov text (still novel, never verbatim) when the corpus is too
  small for the requested length;
- plants several uniquely generated passkeys at controlled depths, so a partial
  recall shows up as "1 of 3" rather than pass/fail;
- scores the nonce anywhere in the reply and flags `truncated` when the model
  spent the whole budget, so a cut-off answer is never silently a miss;
- reports the exact prompt token count and the measured prefill/decode t/s taken
  from the engine's own stderr, not estimates;
- runs one model process at a time and enforces a memory floor via a watchdog;
- writes prompts, a manifest and results.jsonl for reproducibility.

Usage
-----
    python3 tests/test_long_context_needle.py --ctx 32768 --depths 0.1 0.9
    python3 tests/test_long_context_needle.py --ctx 262144 --depths 0.5 \\
        --model gguf/Inkling-2-Mini-APEX-I-NanoPlus-V2.1.gguf \\
        --extra "--basinkv --basinkv-nvme --basinkv-ram-mb 320" \\
        --output /tmp/p36-needle

Exit status is 0 only when every planted passkey was recovered.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf"
CONTROL_TOKEN = re.compile(r"<\|[^|]*\|>")
WORDS = (
    "KESTREL ORCHID LANTERN MERIDIAN CITADEL FATHOM NIMBUS QUARRY SABLE TUNDRA "
    "VESPER ZEPHYR ALMANAC BRAMBLE CAIRN DUNLIN ESTUARY FURROW GANNET HOLLOW"
).split()


@dataclass
class Needle:
    name: str
    nonce: str
    depth: float


@dataclass
class Result:
    model: str
    ctx_target: int
    prompt_tokens: int
    depths: list[float]
    hits: dict[str, bool]
    truncated: bool
    prefill_tps: float | None
    gen_tps: float | None
    peak_hwm_mib: int
    min_avail_mib: int
    seconds: float
    output: str
    extra: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.hits) and all(self.hits.values())


def strip_control_tokens(text: str) -> str:
    return CONTROL_TOKEN.sub(" ", text)


def load_corpus(paths: list[Path]) -> list[str]:
    chunks: list[str] = []
    for path in paths:
        try:
            text = strip_control_tokens(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        text = " ".join(text.split())
        # Split on sentence boundaries so sampling stays grammatical.
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if len(sentence) > 80:
                chunks.append(sentence)
    if not chunks:
        raise SystemExit("no corpus text found")
    return chunks


def markov_text(sentences: list[str], want_chars: int, rng: random.Random) -> str:
    """Novel text with no verbatim span longer than a few words."""
    words = " ".join(sentences).split()
    if len(words) < 64:
        raise SystemExit("corpus too small for Markov extension")
    table: dict[tuple[str, str, str], list[str]] = {}
    for i in range(len(words) - 3):
        table.setdefault(tuple(words[i:i + 3]), []).append(words[i + 3])  # type: ignore[arg-type]
    keys = list(table)
    cur = rng.choice(keys)
    out: list[str] = list(cur)
    size = sum(len(w) + 1 for w in out)
    while size < want_chars:
        nxt = table.get(cur)
        if not nxt:
            cur = rng.choice(keys)
            out.extend((".",) + tuple(cur))
            size += 2 + sum(len(w) + 1 for w in cur)
            continue
        word = rng.choice(nxt)
        out.append(word)
        size += len(word) + 1
        cur = (cur[1], cur[2], word)  # type: ignore[assignment]
    return " ".join(out)


def build_filler(sentences: list[str], want_chars: int, rng: random.Random) -> str:
    """Distinct sentences first, seeded order, Markov only for the overflow."""
    order = sentences[:]
    rng.shuffle(order)
    used: list[str] = []
    size = 0
    for sentence in order:
        if size >= want_chars:
            break
        used.append(sentence)
        size += len(sentence) + 1
    blob = " ".join(used)
    if size < want_chars:
        blob += " " + markov_text(sentences, want_chars - size, rng)
    return blob


def make_prompt(filler: str, needles: list[Needle]) -> str:
    """One plain-text turn; records are interleaved at their depth."""
    cuts = sorted(needles, key=lambda needle: needle.depth)
    pieces: list[str] = []
    cursor = 0
    head = "Read the corpus below carefully. It contains archive records you must remember.\n\n"
    pieces.append(head)
    for needle in cuts:
        stop = int(len(filler) * needle.depth)
        stop = max(stop, cursor)
        pieces.append(filler[cursor:stop])
        pieces.append(
            f"\nIMPORTANT ARCHIVE RECORD: the vault passkey for Admiral {needle.name} "
            f"is {needle.nonce}.\n"
        )
        cursor = stop
    pieces.append(filler[cursor:])
    names = ", ".join(f"Admiral {needle.name}" for needle in needles)
    pieces.append(
        f"\nFinal task: reply with ONLY the passkeys for {names}, one per line, "
        "in that order. No explanation.\n"
    )
    prompt = "".join(pieces)
    if CONTROL_TOKEN.search(prompt):
        raise SystemExit("refusing to run: prompt contains chat control tokens")
    return prompt


def make_needles(depths: list[float], count: int, rng: random.Random) -> list[Needle]:
    slots = [depth for depth in depths for _ in range(count)]
    if len(slots) > len(WORDS):
        raise SystemExit(f"at most {len(WORDS)} needles per run")
    names = rng.sample(WORDS, len(slots))
    return [Needle(name=name, nonce=f"{name}-{rng.randrange(10000, 99999)}", depth=depth)
            for name, depth in zip(names, slots)]


def parse_engine_stats(stderr: str) -> tuple[int | None, float | None, float | None]:
    tokens = None
    for match in re.finditer(r"processing (\d+) input tokens", stderr):
        tokens = int(match.group(1))
    prefill = gen = None
    for match in re.finditer(r"prefill: ([0-9.]+) t/s, generation: ([0-9.]+) t/s", stderr):
        prefill = float(match.group(1))
        gen = float(match.group(2))
    return tokens, prefill, gen


def run_model(args: argparse.Namespace, prompt_path: Path, log_path: Path) -> Result:
    command = [str(ROOT / "p36"), "-m", args.model, "--prompt-file", str(prompt_path),
               "-c", str(args.ctx), "-n", str(args.tokens), "--temp", "0"]
    command.extend(args.extra.split())
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        peak = 0
        floor = 10**9
        killed = False
        while proc.poll() is None:
            try:
                status = Path(f"/proc/{proc.pid}/status").read_text()
                for line in status.splitlines():
                    if line.startswith("VmHWM:"):
                        peak = max(peak, int(line.split()[1]))
            except OSError:
                pass
            try:
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemAvailable:"):
                        floor = min(floor, int(line.split()[1]))
            except OSError:
                pass
            if floor // 1024 < args.min_avail_mb:
                os.killpg(proc.pid, signal.SIGTERM)
                killed = True
                break
            time.sleep(1)
        proc.wait(timeout=args.timeout)
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    if killed:
        raise SystemExit(f"watchdog: MemAvailable fell below {args.min_avail_mb} MiB")
    tokens, prefill, gen = parse_engine_stats(text)
    return Result(model=args.model, ctx_target=args.ctx, prompt_tokens=tokens or 0,
                  depths=[], hits={}, truncated=False, prefill_tps=prefill, gen_tps=gen,
                  peak_hwm_mib=peak // 1024, min_avail_mib=floor // 1024,
                  seconds=round(time.time() - started, 1), output=text)


def score(result: Result, needles: list[Needle], decode_budget: int) -> Result:
    result.depths = [needle.depth for needle in needles]
    result.hits = {needle.nonce: needle.nonce in result.output for needle in needles}
    # A miss that consumed the whole budget is a cut-off answer, not proof the
    # model failed to recall: label it so a rerun with a larger -n is obvious.
    reply = result.output.split("processing")[-1]
    words = len(re.findall(r"\S+", reply))
    result.truncated = (not result.passed) and words >= int(decode_budget * 0.9)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ctx", type=int, required=True, help="context window to allocate")
    parser.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9],
                        help="needle depths as a fraction of the filler")
    parser.add_argument("--needles-per-depth", type=int, default=1,
                        help="distinct passkeys planted at each depth; recall is reported as hits/K")
    parser.add_argument("--compare-dense", action="store_true",
                        help="also run the same prompt without --extra to separate selector loss "
                             "from the model's own long-context limit")
    parser.add_argument("--tokens", type=int, default=256, help="decode budget per run")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--chars-per-token", type=float, default=2.5,
                        help="filler sizing heuristic (C source tokenizes near 2.5, prose 4.0); "
                             "the real count always comes from the engine")
    parser.add_argument("--corpus", nargs="*", default=None,
                        help="corpus files (default: docs, README, tests story, src)")
    parser.add_argument("--extra", default="", help="extra p36 flags, quoted")
    parser.add_argument("--min-avail-mb", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else Path(f"/tmp/p36-needle-{int(time.time())}")
    output_dir.mkdir(parents=True, exist_ok=True)

    corpus_paths = [Path(p) for p in args.corpus] if args.corpus else sorted(
        [ROOT / "README.md", ROOT / "COMPAT.md", ROOT / "tests/long_context_story_prompt.txt"]
        + list((ROOT / "docs").glob("*.md"))
        + [p for p in (ROOT / "src").rglob("*.inc")][:40]
    )
    sentences = load_corpus([p for p in corpus_paths if p.is_file()])
    rng = random.Random(args.seed)

    # Leave room for instructions, records and the decode budget.
    budget_chars = int((args.ctx - args.tokens - 512) * args.chars_per_token)
    filler = build_filler(sentences, budget_chars, rng)

    results: list[Result] = []
    manifest = {"model": args.model, "ctx": args.ctx, "seed": args.seed,
                "extra": args.extra, "runs": []}
    for repeat in range(args.repeats):
        needles = make_needles(args.depths, args.needles_per_depth, rng)
        prompt = make_prompt(filler, needles)
        prompt_path = output_dir / f"prompt-ctx{args.ctx}-r{repeat}.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        log_path = output_dir / f"run-ctx{args.ctx}-r{repeat}.log"
        result = run_model(args, prompt_path, log_path)
        # Sizing is a chars-per-token guess; shrink and retry if the engine says
        # the rendered prompt is over the window.
        attempt = 0
        while "prompt exceeds context" in result.output and attempt < 6:
            budget_chars = int(budget_chars * 0.85)
            filler = build_filler(sentences, budget_chars, random.Random(args.seed))
            prompt = make_prompt(filler, needles)
            prompt_path.write_text(prompt, encoding="utf-8")
            result = run_model(args, prompt_path, log_path)
            attempt += 1
        # Truncation: the model produced a full budget and still missed a nonce.
        result = score(result, needles, args.tokens)
        result.ctx_target = args.ctx
        results.append(result)
        if args.compare_dense and args.extra:
            dense_args = argparse.Namespace(**vars(args))
            dense_args.extra = ""
            dense_prompt = output_dir / f"dense-ctx{args.ctx}-r{repeat}.txt"
            dense_prompt.write_text(prompt, encoding="utf-8")
            dense_log = output_dir / f"dense-ctx{args.ctx}-r{repeat}.log"
            dense = run_model(dense_args, dense_prompt, dense_log)
            dense = score(dense, needles, args.tokens)
            results.append(dense)
            print(f"    dense control: {sum(dense.hits.values())}/{len(needles)} "
                  f"prefill={dense.prefill_tps or 0:.1f} t/s gen={dense.gen_tps or 0:.1f} t/s")
        manifest["runs"].append({
            "repeat": repeat,
            "needles": [needle.__dict__ for needle in needles],
            "prompt": prompt_path.name,
            "log": log_path.name,
            "hits": result.hits,
            "truncated": result.truncated,
            "prompt_tokens": result.prompt_tokens,
            "prefill_tps": result.prefill_tps,
            "gen_tps": result.gen_tps,
            "peak_hwm_mib": result.peak_hwm_mib,
            "min_avail_mib": result.min_avail_mib,
            "seconds": result.seconds,
        })
        if result.passed:
            flag = "PASS"
        elif result.truncated:
            flag = "INCOMPLETE"   # budget exhausted mid-answer: rerun with a larger --tokens
        else:
            flag = "FAIL"
        recall = sum(result.hits.values())
        print(f"[{flag}] recall={recall}/{len(needles)} ctx={args.ctx} repeat={repeat} "
              f"tokens={result.prompt_tokens} "
              f"prefill={result.prefill_tps or 0:.1f} t/s gen={result.gen_tps or 0:.1f} t/s "
              f"hwm={result.peak_hwm_mib} MiB")
        for nonce, hit in result.hits.items():
            print(f"    {'ok  ' if hit else 'MISS'} {nonce} depth-planted={needles[[n.nonce for n in needles].index(nonce)].depth}")

    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.__dict__) + "\n")
    print(f"artifacts in {output_dir}")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
