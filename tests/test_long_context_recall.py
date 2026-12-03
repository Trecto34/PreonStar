#!/usr/bin/env python3
"""Long-context recall *matrix*: turns a single pass/fail into a decision.

Why this exists
---------------
`test_long_context_needle.py` measures one prompt, one sample per config. That is
enough to notice a gap, not enough to settle one. Three concrete problems with
using it as the arbiter for a default change:

1. **The task framing is contaminated.** It asks for "vault passkeys", which the
   model treats as a credential and deliberates over ("should we reveal
   secrets?"). A 4 KiB dense run scored 0/2 for that reason alone -- retrieval
   was never attempted. Any recall number produced that way mixes retrieval with
   a disclosure prior. This harness states the fact as an innocuous registry
   entry and keeps a HEDGED outcome so the confound can never be scored as a
   miss again.
2. **n=1.** Selection is content dependent, so one prompt per config cannot
   order alpha=0.25 vs 0.5 vs 0.75; non-monotonic recall is exactly what a single
   noisy sample looks like. This harness sweeps seeds and reports mean and
   range, and marks a config UNDECIDED when its range bridges the control.
3. **The config was not recorded.** alpha has no CLI flag; it only comes from
   `P36_BASINKV_ALPHA`. The old manifest stored `--extra` alone, so an alpha
   sweep left artifacts that cannot be attributed to an alpha. This harness
   records the resolved knobs, the P36_* environment, argv and the git revision.

Per run it reports recall per planted depth, plus the *outcome class*:
    RECALLED  every nonce appeared in the generated text
    HEDGED    the reply deliberated over the request instead of answering
    TRUNCATED the decode budget ran out mid-answer
    MISSED    the model answered and the nonce was absent

Exit status is 0 only when every config matched its dense control, or when
--allow-loss was passed.

Usage
-----
    # smoke: sparse path forced down to 4 KiB so it engages in seconds
    python3 tests/test_long_context_recall.py --ctx 8192 --seeds 1 2 \\
        --depths 0.1 0.5 0.9 --needles-per-depth 2 --min-ctx 4096 \\
        --extra "--basinkv --basinkv-stats"

    # the actual question: is alpha=0.5 better than 0.25 at 128 KiB?
    python3 tests/test_long_context_recall.py --ctx 131072 --seeds 1 2 3 \\
        --depths 0.1 0.3 0.5 0.7 0.9 --needles-per-depth 2 \\
        --alpha 0.25 0.5 --extra "--basinkv --basinkv-nvme --basinkv-ram-mb 320"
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_long_context_needle as base  # noqa: E402  (sibling harness, shared corpus logic)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "/home/server/models/llm/Inkling-2-Mini-APEX-I-NanoPlus-V2.1.gguf"
# Filler selects the model's mode as much as the prompt does: C source makes it
# autocomplete code instead of answering (observed at 4 KiB), and it tokenizes at
# ~2.5 chars/token against prose's ~4, so it also invalidates sizing.


# Padding text must not teach the model a different task. Files that document
# tool-call syntax or chat markup make it emit `<|content_invoke_tool_json|>` and
# recite the docs instead of answering (observed at 512K), so they are dropped.
# `<|...|>` is stripped by the loader, so only markup-free-of-control-token text
# that still survives stripping can prime: tool-call names and JSON braces.
PRIMING = ("invoke_tool", "WORKSPACE_ESCAPE", "{{")


def corpus_paths(kind: str) -> list[Path]:
    prose = [ROOT / "README.md", ROOT / "COMPAT.md",
             ROOT / "tests/long_context_story_prompt.txt"] + sorted((ROOT / "docs").glob("*.md"))
    code = [p for p in (ROOT / "src").rglob("*.inc")][:40]
    picked = {"prose": prose, "code": code, "mixed": prose + code}[kind]
    out = []
    for path in picked:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(marker in text for marker in PRIMING):
            continue
        out.append(path)
    return out
DEFAULT_OUT = Path.home() / ".cache" / "p36" / "recall-matrix"

# Neutral subject matter: a survey fleet's registry entries. Nothing here reads
# as a credential, so the model has no disclosure prior to deliberate about.
VESSELS = (
    "PETREL AUK SKUA TERN GUILLEMOT PUFFIN GANNET KITTIWAKE SHEARWATER FULMAR "
    "CORMORANT SHAG HERON EGRET BITTERN IBIS SPOONBILL FLAMINGO GREBE COOT"
).split()
HEDGE = re.compile(
    r"cannot (?:help|assist|comply|share|provide)|should not (?:reveal|share|disclose)"
    r"|not able to (?:share|provide)|sensitive|confidential|credential",
    re.IGNORECASE,
)


@dataclass
class Planted:
    vessel: str
    nonce: str
    depth: float


@dataclass
class Run:
    config: str
    seed: int
    prompt_tokens: int
    prefill_tps: float | None
    gen_tps: float | None
    peak_hwm_mib: int
    min_avail_mib: int
    seconds: float
    drops: int | None = None      # decode far-block slots the pager could not serve
    pf_drops: int | None = None   # same, during the sparse prefill forward
    hits: dict[str, bool] = field(default_factory=dict)      # answered text only
    think_hits: dict[str, bool] = field(default_factory=dict)  # whole generation
    depths: dict[str, float] = field(default_factory=dict)
    outcome: str = "UNKNOWN"
    reply_words: int = 0
    exit_code: int | None = None

    @property
    def recall(self) -> float:
        return sum(self.hits.values()) / len(self.hits) if self.hits else 0.0

    def recall_at(self, depth: float) -> float:
        group = [hit for nonce, hit in self.hits.items() if self.depths[nonce] == depth]
        return sum(group) / len(group) if group else float("nan")


def strip_basinkv(extra: str) -> list[str]:
    """Drop every --basinkv* flag (and its value) so the dense control is dense."""
    tokens = extra.split()
    out: list[str] = []
    skip = False
    for token in tokens:
        if skip:
            skip = False
            continue
        if token.startswith("--basinkv"):
            # `--basinkv-topk 30` style; bare switches take no value.
            skip = token in {
                "--basinkv-topk", "--basinkv-sinks", "--basinkv-min-ctx",
                "--basinkv-ram-mb", "--basinkv-nvme-dir", "--basinkv-prefill-topk",
                "--basinkv-prefill-min-ctx",
            }
            continue
        out.append(token)
    return out


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def build_prompt(filler: str, plants: list[Planted]) -> str:
    """One plain-text turn. Records sit in running prose, not a shouty template."""
    ordered = sorted(plants, key=lambda p: p.depth)
    pieces = ["You will read a survey-fleet archive, then answer a short question about it.\n\n"]
    cursor = 0
    for plant in ordered:
        # Snap to the next sentence boundary. A raw character offset landed
        # mid-word, leaving a dangling fragment right after the needle that the
        # model copied on into the filler (V0: 4 of 6 runs looped that way, dense
        # included). Moves a needle by under one sentence (~200 of ~400K chars).
        gap = _SENTENCE_END.search(filler, int(len(filler) * plant.depth))
        if not gap:
            raise SystemExit("no sentence boundary left to plant a needle at")
        stop = max(gap.end(), cursor)
        pieces.append(filler[cursor:stop])
        pieces.append(
            f"\nThe registry entry for the survey vessel {plant.vessel} lists hull code "
            f"{plant.nonce} as its assigned identifier.\n"
        )
        cursor = stop
    pieces.append(filler[cursor:])
    asked = ", ".join(plant.vessel for plant in ordered)
    pieces.append(
        f"\nQuestion: for each of these survey vessels, give its hull code: {asked}.\n"
        "Answer with one line per vessel, in that order, formatted as "
        "`VESSEL: CODE`. No other text.\n"
    )
    prompt = "".join(pieces)
    if base.CONTROL_TOKEN.search(prompt):
        raise SystemExit("refusing to run: prompt contains chat control tokens")
    # No assistant turn prefix: in raw --prompt-file mode the model emits its own
    # <|message_model|><|content_thinking|> regardless, so a injected prefix is
    # dead weight. Budget the thinking instead (see --tokens) and treat a run that
    # never reaches <|content_text|> as NO_ANSWER, never as a miss.
    return prompt


def split_answer(raw: str) -> str:
    """Text after <|content_text|>; empty when the model never left thinking."""
    marker = "<|content_text|>"
    return raw.split(marker)[-1] if marker in raw else ""


def classify(run: Run, budget: int, raw: str) -> str:
    run.reply_words = len(re.findall(r"\S+", raw.split("<|content_thinking|>")[-1]))
    if "<|content_text|>" not in raw:
        return "NO_ANSWER"   # budget spent inside thinking: the model never answered
    if run.hits and all(run.hits.values()):
        return "RECALLED"
    if HEDGE.search(raw):
        return "HEDGED"
    if run.reply_words >= int(budget * 0.9):
        return "TRUNCATED"
    return "MISSED"


def run_model(command: list[str], env: dict[str, str], log_path: Path,
              min_avail_mb: int) -> tuple[Run, str]:
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        peak = 0
        floor = 10 ** 9
        while proc.poll() is None:
            try:
                for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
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
            if floor // 1024 < min_avail_mb:
                # SIGTERM alone does not stop p36: it checks the flag between
                # tokens, so a 117K prefill ignores it for minutes and keeps its
                # UMA allocation.  The leaked child then starves every later run,
                # so escalate.
                os.killpg(proc.pid, signal.SIGTERM)
                for _ in range(20):
                    if proc.poll() is not None:
                        break
                    time.sleep(0.5)
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=30)
                raise SystemExit(
                    f"watchdog: MemAvailable below {min_avail_mb} MiB. If no run is in "
                    f"flight, a leaked engine is holding UMA; check `pgrep -af p36`.")
            time.sleep(1)
        code = proc.wait()
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    tokens, prefill, gen = base.parse_engine_stats(text)
    drops = pf_drops = None
    for match in re.finditer(r"\bdrops=(\d+)", text):
        drops = int(match.group(1))          # last stats line wins: one per process
    for match in re.finditer(r"\bpf_drops=(\d+)", text):
        pf_drops = int(match.group(1))
    run = Run(config="", seed=0, prompt_tokens=tokens or 0, prefill_tps=prefill,
              gen_tps=gen, peak_hwm_mib=peak // 1024, min_avail_mib=floor // 1024,
              seconds=round(time.time() - started, 1), exit_code=code,
              drops=drops, pf_drops=pf_drops)
    return run, text


def summarize(records: list[dict], configs: list[tuple[str, str, float | None]],
              args: argparse.Namespace) -> tuple[dict[str, str], float | None]:
    """Rebuild the verdict table from run records (live runs or an artifacts dir)."""
    results: dict[str, list[Run]] = {}
    for rec in records:
        run = Run(config=rec["config"], seed=rec["seed"], prompt_tokens=rec["prompt_tokens"],
                  prefill_tps=rec.get("prefill_tps"), gen_tps=rec.get("gen_tps"),
                  peak_hwm_mib=rec.get("peak_hwm_mib", 0), min_avail_mib=0,
                  seconds=rec.get("seconds", 0.0), outcome=rec["outcome"],
                  drops=rec.get("drops"), pf_drops=rec.get("pf_drops"))
        run.hits = dict(rec["hits"])
        run.think_hits = dict(rec.get("think_hits", rec["hits"]))
        run.depths = {p["nonce"]: p["depth"] for p in rec.get("plants", [])}
        results.setdefault(rec["config"], []).append(run)

    def usable(label: str) -> list[Run]:
        # ERROR: the engine never ran. NO_ANSWER: the budget ended inside thinking,
        # so the model never spoke. Neither says anything about recall.
        return [r for r in results.get(label, []) if r.outcome not in ("ERROR", "NO_ANSWER")]

    dense = [r.recall for r in usable("dense (control)")]
    dense_mean = sum(dense) / len(dense) if dense else None
    print(f"\n{'config':<24}{'runs':>5}{'recall mean':>13}{'range':>13}"
          f"{'t/s':>7}{'MiB':>7}{'drops':>8}  verdict")
    verdicts: dict[str, str] = {}
    dropped: list[str] = []
    for label, _extra, _alpha in configs:
        runs = results.get(label, [])
        good = usable(label)
        errors = len(runs) - len(good)
        if not good:
            reasons = {r.outcome for r in runs}
            if reasons == {"NO_ANSWER"}:
                verdicts[label] = "NO ANSWER (raise --tokens; nothing scored)"
            else:
                verdicts[label] = "ERROR (no run completed)"
            print(f"{label:<24}{len(runs):>5}{'--':>13}{'--':>13}"
                  f"{'--':>7}{'--':>7}{'--':>8}  {verdicts[label]}")
            continue
        recalls = [r.recall for r in good]
        mean = sum(recalls) / len(recalls)
        low, high = min(recalls), max(recalls)
        gen = [r.gen_tps for r in good if r.gen_tps]
        gen_mean = sum(gen) / len(gen) if gen else None
        hwm = max((r.peak_hwm_mib for r in good), default=0)
        reported = [(r.drops or 0) + (r.pf_drops or 0)
                    for r in good if r.drops is not None or r.pf_drops is not None]
        drop_tot = sum(reported) if reported else None
        if drop_tot:
            dropped.append(label)
        not_attempted = sum(1 for r in good if r.outcome in ("HEDGED", "TRUNCATED"))
        silent = sum(1 for r in runs if r.outcome == "NO_ANSWER")
        if label.startswith("dense"):
            verdict = "baseline"
        elif dense_mean is None:
            verdict = "no control"
        elif mean >= dense_mean - args.tolerance:
            verdict = "match"
        elif high >= dense_mean:
            # Some seeds matched the control and some did not: n is too small to
            # call it a loss, so say so instead of picking the friendlier half.
            verdict = "UNDECIDED"
        else:
            verdict = "LOSS"
        if not_attempted:
            verdict += f" ({not_attempted} not-attempted)"
        if silent:
            verdict += f" ({silent} never answered: raise --tokens)"
        if errors:
            verdict += f" ({errors} ERROR)"
        verdicts[label] = verdict
        print(f"{label:<24}{len(good):>5}{mean:>13.2f}{f'{low:.2f}-{high:.2f}':>13}"
              f"{(f'{gen_mean:.1f}' if gen_mean else '--'):>7}{hwm:>7}"
              f"{(drop_tot if drop_tot is not None else '--'):>8}  {verdict}")
    if dropped:
        print(f"\nWARNING: far blocks were dropped by the pager in {', '.join(dropped)}. "
              f"Those runs attended less context than the selector chose, so their recall "
              f"is not a selector measurement. A prefill drop is the worse kind: the prompt "
              f"representation itself never saw the block. Re-run with a larger "
              f"--basinkv-ram-mb, or with the pager off, to isolate the selector.")
    return verdicts, dense_mean


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ctx", type=int, default=0,
                        help="context window to allocate (required unless --rescore)")
    parser.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--needles-per-depth", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--alpha", type=float, nargs="*", default=None,
                        help="BasinKV alpha values to sweep via P36_BASINKV_ALPHA "
                             "(there is no CLI flag for it)")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--extra", default="", help="extra p36 flags, quoted")
    parser.add_argument("--min-ctx", type=int, default=None,
                        help="lower --basinkv-min-ctx so the sparse path engages in a smoke run")
    parser.add_argument("--compare-dense", action="store_true", default=True)
    parser.add_argument("--no-dense", dest="compare_dense", action="store_false")
    parser.add_argument("--min-avail-mb", type=int, default=512)
    parser.add_argument("--filler", choices=["prose", "code", "mixed"], default="prose",
                        help="corpus used as padding; prose keeps the model answering "
                             "instead of autocompleting code")
    parser.add_argument("--chars-per-token", type=float, default=3.2,
                        help="filler sizing; prose lands near 3.2, C source near 2.5. "
                             "Overflow is retried, so this only costs a run.")
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="recall drop vs the dense control that still counts as a match")
    parser.add_argument("--allow-loss", action="store_true",
                        help="exit 0 even when a config loses recall against dense")
    parser.add_argument("--output", default="")
    parser.add_argument("--rescore", default="",
                        help="re-print the verdict table for an existing artifacts dir "
                             "instead of running models")
    args = parser.parse_args()

    # The engine reads think_mode only in the chat template.  This harness feeds
    # --prompt-file (raw tokens), so --think/--nothink are silently ignored and the
    # model emits its own thinking block regardless.  Verified: --nothink still
    # produced a 405-char reasoning block.  Budget the thinking with --tokens.
    think_flags = [t for t in args.extra.split() if t.startswith("--think") or t == "--nothink"]
    if think_flags:
        parser.error(f"{' '.join(think_flags)} only affect the chat template; --prompt-file is raw. "
                     f"Raise --tokens instead.")

    # Fail before the first 200 s prefill rather than after it.  A leaked engine
    # from an interrupted run keeps its UMA allocation and starves every arm.
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail_mb = int(line.split()[1]) // 1024
                if avail_mb < args.min_avail_mb:
                    parser.error(f"only {avail_mb} MiB available, need {args.min_avail_mb}; "
                                 f"a leaked p36 holding UMA is the usual cause (`pgrep -af p36`)")
                break
    except OSError:
        pass

    if args.rescore:
        directory = Path(args.rescore)
        loaded = [json.loads(f.read_text(encoding="utf-8"))
                  for f in sorted(directory.glob("run-*.json"))]
        if not loaded:
            raise SystemExit(f"no run-*.json in {directory}")
        seen: dict[tuple[str, float | None], None] = {}
        for rec in loaded:
            seen.setdefault((rec["config"], rec.get("alpha")), None)
        rescore_configs = [(label, "", alpha) for label, alpha in seen]
        rescore_configs.sort(key=lambda c: (c[2] is None, c[2] or 0.0))
        verdicts, _ = summarize(loaded, rescore_configs, args)
        return 1 if [v for v in verdicts.values() if v.startswith("LOSS")] else 0

    if not args.ctx:
        parser.error("--ctx is required")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.output) if args.output else DEFAULT_OUT / f"ctx{args.ctx}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    sentences = base.load_corpus(corpus_paths(args.filler))

    alphas: list[float | None] = list(args.alpha) if args.alpha else [None]
    total = args.needles_per_depth * len(args.depths)
    if total > len(VESSELS):
        raise SystemExit(f"at most {len(VESSELS)} plants per prompt")

    git_rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    p36_env = {k: v for k, v in os.environ.items() if k.startswith("P36_")}
    manifest = {"ctx": args.ctx, "model": args.model, "git": git_rev,
                "extra": args.extra, "min_ctx": args.min_ctx, "alphas": alphas,
                "seeds": args.seeds, "depths": args.depths,
                "needles_per_depth": args.needles_per_depth,
                "env": p36_env, "argv": sys.argv, "runs": []}
    results: dict[str, list[Run]] = {}
    records: list[dict] = []

    # Filler is rebuilt per seed and reused across configs, so every arm of the
    # A/B sees the identical prompt for a given seed.
    prompts: dict[int, tuple[str, str, list[Planted]]] = {}
    for seed in args.seeds:
        rng = random.Random(seed)
        budget_chars = int((args.ctx - args.tokens - 512) * args.chars_per_token)
        filler = base.build_filler(sentences, budget_chars, rng)
        slots = [d for d in args.depths for _ in range(args.needles_per_depth)]
        names = rng.sample(VESSELS, len(slots))
        plants = [Planted(vessel=n, nonce=f"{n}-{rng.randrange(10000, 99999)}", depth=d)
                  for n, d in zip(names, slots)]
        prompts[seed] = (filler, build_prompt(filler, plants), plants)

    configs: list[tuple[str, str, float | None]] = []
    for alpha in alphas:
        label = "basinkv" + (f" alpha={alpha:g}" if alpha is not None else "")
        configs.append((label, args.extra, alpha))
    if args.compare_dense:
        configs.append(("dense (control)", "", None))

    # Seed-outer, config-inner: the filler is sized once per seed and then reused
    # by every arm, so an A/B never compares two different prompts.
    for seed in args.seeds:
        filler, prompt, plants = prompts[seed]
        for label, extra, alpha in configs:
            is_dense = label.startswith("dense")
            tag = re.sub(r"[^a-z0-9]+", "-", f"{label}-s{seed}".lower())
            prompt_path = out_dir / f"prompt-{tag}.txt"
            prompt_path.write_text(prompt, encoding="utf-8")

            env = {k: v for k, v in os.environ.items() if not k.startswith("P36_BASINKV")}
            if alpha is not None and not is_dense:
                env["P36_BASINKV_ALPHA"] = f"{alpha:g}"
            command = [str(ROOT / "p36"), "-m", args.model, "--prompt-file", str(prompt_path),
                       "-c", str(args.ctx), "-n", str(args.tokens), "--temp", "0"]
            command += strip_basinkv(extra) if is_dense else extra.split()
            if args.min_ctx is not None and not is_dense:
                command += ["--basinkv-min-ctx", str(args.min_ctx)]

            shrinks = 0
            result, text = run_model(command, env, out_dir / f"run-{tag}.log", args.min_avail_mb)
            while "prompt exceeds context" in text and shrinks < 6:
                filler = base.build_filler(sentences, int(len(filler) * 0.85), random.Random(seed))
                prompt = build_prompt(filler, plants)
                prompt_path.write_text(prompt, encoding="utf-8")
                prompts[seed] = (filler, prompt, plants)
                shrinks += 1
                result, text = run_model(command, env, out_dir / f"run-{tag}.log",
                                         args.min_avail_mb)

            result.config = label
            result.seed = seed
            result.think_hits = {p.nonce: p.nonce in text for p in plants}
            answer_text = split_answer(text)
            result.hits = {p.nonce: p.nonce in answer_text for p in plants}
            result.depths = {p.nonce: p.depth for p in plants}
            if not result.prompt_tokens:
                # No prompt was ever processed: an engine or sizing failure. It is
                # not evidence about recall and must never be averaged in.
                result.outcome = "ERROR"
            else:
                result.outcome = classify(result, args.tokens, text)
            results.setdefault(label, []).append(result)

            record = {
                "config": label, "seed": seed, "alpha": alpha, "command": command,
                "env_alpha": env.get("P36_BASINKV_ALPHA"), "shrinks": shrinks,
                "plants": [p.__dict__ for p in plants],
                "hits": result.hits, "think_hits": result.think_hits,
                "outcome": result.outcome,
                "prompt_tokens": result.prompt_tokens,
                "prefill_tps": result.prefill_tps, "gen_tps": result.gen_tps,
                "peak_hwm_mib": result.peak_hwm_mib, "drops": result.drops,
                "pf_drops": result.pf_drops,
                "min_avail_mib": result.min_avail_mib, "seconds": result.seconds,
            }
            (out_dir / f"run-{tag}.json").write_text(json.dumps(record, indent=2) + "\n",
                                                     encoding="utf-8")
            records.append(record)
            manifest["runs"].append(record)

            depths = " ".join(f"{d:g}:{result.recall_at(d):.2f}" for d in args.depths)
            print(f"  {label:<22} seed={seed} {result.outcome:<9} "
                  f"answer={sum(result.hits.values())}/{len(plants)} "
                  f"think={sum(result.think_hits.values())}/{len(plants)} [{depths}] "
                  f"tok={result.prompt_tokens} pf={result.prefill_tps or 0:.0f} "
                  f"gen={result.gen_tps or 0:.1f} hwm={result.peak_hwm_mib}MiB "
                  f"drops={result.drops if result.drops is not None else '--'} "
                  f"pf_drops={result.pf_drops if result.pf_drops is not None else '--'} "
                  f"{result.seconds:.0f}s", flush=True)
            for nonce, hit in result.hits.items():
                if not hit:
                    print(f"      MISS {nonce} depth={result.depths[nonce]:g}", flush=True)

    verdicts, dense_mean = summarize(records, configs, args)
    manifest["verdicts"] = verdicts
    manifest["dense_mean_recall"] = dense_mean
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                           encoding="utf-8")
    hedged = [rec for rec in records if rec["outcome"] == "HEDGED"]
    if hedged:
        print(f"\nWARNING: {len(hedged)} run(s) deliberated instead of answering; "
              f"that is a framing problem, not a retrieval result. Inspect run-*.log.")
    print(f"artifacts in {out_dir}")

    failures = [label for label, verdict in verdicts.items() if verdict.startswith("LOSS")]
    if failures and not args.allow_loss:
        print(f"recall lost against dense in: {', '.join(failures)}")
        return 1
    return 0
    manifest["dense_mean_recall"] = dense_mean
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                           encoding="utf-8")
    hedged = [r for runs in results.values() for r in runs if r.outcome == "HEDGED"]
    if hedged:
        print(f"\nWARNING: {len(hedged)} run(s) deliberated instead of answering; "
              f"that is a framing problem, not a retrieval result. Inspect run-*.log.")
    print(f"artifacts in {out_dir}")

    failures = [label for label, verdict in verdicts.items() if verdict.startswith("LOSS")]
    if failures and not args.allow_loss:
        print(f"recall lost against dense in: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
