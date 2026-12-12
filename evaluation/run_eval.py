"""Score the classifier against the golden set.

Run it from the repository root:

    python -m evaluation.run_eval                      # the default prompt
    python -m evaluation.run_eval --prompt v1          # compare versions
    python -m evaluation.run_eval --repeat 3           # same cases, three times
    python -m evaluation.run_eval --min 70             # fail below 70%

The number this prints is the only honest answer to "does it work?". A single
run also hides how unstable the model is, which is what --repeat is for: the
same question asked three times can route three different ways, and an average
over one run would never show it.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

# Importing the service means the evaluation measures the code that actually
# serves /classify, not a copy of it that can drift.
from services.classify import PROMPTS, classify_question
from services.llm import LLMError

# The golden set is in Greek and the Windows console still defaults to cp1252,
# which raises UnicodeEncodeError the moment a question is printed. Reconfiguring
# the stream is less intrusive than stripping the data to fit the terminal.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


CASES = Path(__file__).with_name("eval_cases.json")

# The fields checked by exact value. summary is deliberately absent: it is free
# text, so it is scored by judge.py with a rubric instead.
FIELDS = ("topic", "intent", "needs_code", "lecture")


def load_cases() -> list[dict]:
    return json.loads(CASES.read_text(encoding="utf8"))


async def run_once(
    case: dict, model: str | None, prompt: str, force_level: str | None = None
) -> tuple[dict, dict]:
    """Classify one case. Returns (per-field results, metrics)."""
    try:
        result = await classify_question(case["question"], model, prompt, force_level)
    except LLMError as exc:
        # A refused or malformed answer is a failure of every field, not a
        # crash: the run has to finish so the other cases still get scored.
        return {f: False for f in FIELDS}, {"error": str(exc)}

    card = result["card"]
    got = {f: getattr(card, f) for f in FIELDS}
    hits = {f: got[f] == case["expect"][f] for f in FIELDS}
    return hits, {
        "got": got,
        "summary": card.summary,
        "cost_usd": result["cost_usd"],
        "seconds": result["seconds"],
        "model": result["model"],
        "level": result["level"],
        "attempts": result["attempts"],
    }


async def main() -> int:
    ap = argparse.ArgumentParser(description="Score the classifier on the golden set")
    ap.add_argument("--prompt", default="v2", choices=sorted(PROMPTS))
    ap.add_argument("--model", default=None, help="LiteLLM model name")
    ap.add_argument("--repeat", type=int, default=1, help="Runs per case")
    ap.add_argument("--min", type=float, default=None,
                    help="Exit non-zero below this percentage, for CI")
    ap.add_argument("--hard-only", action="store_true", help="Only the hard cases")
    ap.add_argument("--level", default=None, choices=["prompt_only", "json_mode"],
                    help="Give up the guarantee this model could have, to score "
                         "the same model with and without it")
    args = ap.parse_args()

    cases = load_cases()
    if args.hard_only:
        cases = [c for c in cases if c["hard"]]

    print(f"prompt {args.prompt} · {len(cases)} cases x {args.repeat} "
          f"· {len(FIELDS)} fields")
    print()

    per_field = {f: 0 for f in FIELDS}
    checks = 0
    cost = 0.0
    answered_seconds = 0.0
    started = time.perf_counter()
    unstable: list[str] = []
    failures: list[str] = []
    model_used = args.model or "(default)"
    level_used = "?"
    retried = 0

    for case in cases:
        marks = []
        for _ in range(args.repeat):
            hits, meta = await run_once(case, args.model, args.prompt, args.level)
            checks += len(FIELDS)
            for f in FIELDS:
                per_field[f] += hits[f]
            cost += meta.get("cost_usd", 0.0)
            answered_seconds += meta.get("seconds", 0.0)
            model_used = meta.get("model", model_used)
            level_used = meta.get("level", level_used)
            retried += max(0, meta.get("attempts", 1) - 1)
            marks.append(hits)
            if "error" in meta:
                failures.append(f"  case {case['id']}: {meta['error']}")
            else:
                for f in FIELDS:
                    if not hits[f]:
                        failures.append(
                            f"  case {case['id']} {f}: expected "
                            f"{case['expect'][f]!r}, got {meta['got'][f]!r}"
                        )

        scores = [sum(m.values()) for m in marks]
        flag = "H" if case["hard"] else " "
        if args.repeat > 1 and len(set(scores)) > 1:
            unstable.append(f"  case {case['id']}: {scores} out of {len(FIELDS)}")
            flag += "~"
        total = sum(scores)
        print(f"  [{flag:<2}] case {case['id']:>2}  "
              f"{total:>2}/{len(FIELDS) * args.repeat}  {case['question'][:52]}")

    hit = sum(per_field.values())
    pct = 100 * hit / checks if checks else 0.0
    print()
    elapsed = time.perf_counter() - started
    # Two numbers, because they answer different questions. elapsed is what the
    # run cost in wall-clock time, failures included. answered is the time the
    # provider spent on calls that came back, which is the per-question latency
    # the endpoint will show. A rejected answer still took time and still shows
    # up in elapsed, which is why reporting only the second one read as 0.0s.
    # The level belongs next to the score. Reading 84% without knowing a schema
    # was enforced, or 67% without knowing it was not, invites crediting the
    # prompt for what the provider did.
    print(f"score {hit}/{checks} = {pct:.0f}%   model {model_used}   "
          f"guarantee {level_used}"
          + (f"   {retried} retried" if retried else ""))
    print(f"{elapsed:.0f}s elapsed, {answered_seconds:.0f}s in answered calls   "
          f"${cost:.4f} (answered calls only)")
    print("per field: " + "  ".join(
        f"{f} {100 * per_field[f] / (len(cases) * args.repeat):.0f}%" for f in FIELDS
    ))

    if unstable:
        print()
        print("same case, different score between runs:")
        print("\n".join(unstable))
    if failures:
        print()
        print("misses:")
        print("\n".join(failures[:20]))
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")

    if args.min is not None and pct < args.min:
        print()
        print(f"below the {args.min:.0f}% floor")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
