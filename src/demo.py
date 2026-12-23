"""Live demo: score one essay through the frozen prompt and print a table.

The essay comes from a text file argument, ``--text``, stdin
(``-`` as the file argument, or simply piped input), or one row
sampled from a CSV with ``--csv`` (seeded by ``--seed``, default 42).
Scoring uses
``src/scorer.py`` unchanged: the system prompt is ``prompt.md``
verbatim, one structured OpenRouter call on the pinned endpoint, and
quotes are verified against the essay text. This is the interview
demo path, so it stays a thin wrapper with no extra logic.

Examples, run from the repository root:

    python src/demo.py essay.txt

    python src/demo.py --text "My essay text..."

    cat essay.txt | python src/demo.py -

    python src/demo.py essay.txt --json

    python src/demo.py --csv data/ELLIPSE_Final_github_train.csv --seed 42
"""

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from typing import Any

from models import DemoArgs
from openrouter_client import OpenRouterClient
from scorer import CRITERIA, load_prompt, prompt_sha256, read_rows, score_one
from settings import settings

QUOTE_DISPLAY_LIMIT = 80


def resolve_essay(args: DemoArgs) -> tuple[str, str]:
    """Resolve (essay_id, text) from --csv, --text, a file, or stdin.

    With ``--csv``, one row with non-empty text is sampled using
    ``random.Random(args.seed)``; ID and condition columns are
    auto-detected by ``scorer.read_rows`` (ELLIPSE, manipulated, and
    anonymised shapes all work). The sampled ID is used in the record.
    """
    sources = [args.csv is not None, args.text is not None, args.text_file is not None]
    if sum(sources) > 1:
        raise ValueError("Give only one of --csv, --text, or a text file.")
    if args.csv is not None:
        rows = [
            row
            for row in read_rows(args.csv, None, None, None, args.condition, None)
            if row[2].strip()
        ]
        if not rows:
            raise ValueError(f"No non-empty essays found in {args.csv}.")
        essay_id, _condition, text = random.Random(args.seed).choice(rows)
        print(
            f"Sampled essay_id={essay_id} from {args.csv} (seed={args.seed})",
            file=sys.stderr,
        )
    else:
        essay_id = args.essay_id or "demo-essay"
        if args.text is not None:
            text = args.text
        elif args.text_file is not None and args.text_file != "-":
            text = Path(args.text_file).read_text(encoding="utf-8-sig")
        elif args.text_file == "-" or not sys.stdin.isatty():
            text = sys.stdin.read()
        else:
            raise ValueError(
                "No essay text given. Pass a text file, --text, --csv, or pipe input."
            )
    text = text.strip()
    if not text:
        raise ValueError("Essay text is empty.")
    return essay_id, text


def _display_quote(quote: str) -> str:
    if len(quote) <= QUOTE_DISPLAY_LIMIT:
        return quote
    return quote[: QUOTE_DISPLAY_LIMIT - 1] + "…"


def format_record(record: dict[str, Any]) -> str:
    """Human-readable per-criterion table for one scorer record."""
    if record["status"] != "ok":
        return (
            f"Scoring failed (status={record['status']}): {record['error']}\n"
            f"model={record['model']} endpoint={record['endpoint']} "
            f"temperature={record['temperature']}"
        )
    lines = [
        f"{'Criterion':<12} {'Score':>5} {'Conf':>5}  {'Quote':<5}  Quote",
        f"{'-' * 12} {'-' * 5} {'-' * 5}  {'-' * 5}  {'-' * 40}",
    ]
    for criterion in CRITERIA:
        criterion_scores = record["scores"][criterion]
        valid = record["quote_valid"][criterion]
        lines.append(
            f"{criterion.capitalize():<12} "
            f"{criterion_scores['score']:>5.1f} "
            f"{criterion_scores['confidence']:>5.2f}  "
            f"{'yes' if valid else 'NO':<5}  "
            f"{_display_quote(criterion_scores['quote'])}"
        )
    lines.append(
        f"model={record['model']} endpoint={record['endpoint']} "
        f"temperature={record['temperature']} "
        f"seconds={record['elapsed_seconds']}"
    )
    return "\n".join(lines)


async def run(args: DemoArgs) -> int:
    essay_id, essay_text = resolve_essay(args)
    prompt_text = load_prompt(args.prompt)
    if not settings.openrouter_api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and "
            "fill in the key, or export the variable in the environment."
        )
    client = OpenRouterClient(
        api_key=settings.openrouter_api_key,
        model=settings.model,
        title="ELLIPSE essay scorer (demo)",
        provider_endpoint=settings.endpoint,
    )
    try:
        record = await score_one(
            client,
            prompt_text,
            prompt_sha256(prompt_text),
            essay_id,
            args.condition,
            essay_text,
            max_tokens=16384,
        )
    finally:
        await client.aclose()
    if args.json:
        print(json.dumps(record, ensure_ascii=False, indent=2))
    elif record["status"] == "ok":
        print(format_record(record))
    else:
        print(format_record(record), file=sys.stderr)
    return 0 if record["status"] == "ok" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument(
        "text_file",
        nargs="?",
        default=None,
        help="Essay text file, or - to read stdin.",
    )
    parser.add_argument("--text", default=None, help="Essay text directly.")
    parser.add_argument(
        "--csv",
        default=None,
        help="Sample one essay from this CSV (ELLIPSE, manipulated, or anonymised shape).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for --csv sampling (default: 42).",
    )
    parser.add_argument("--prompt", default="prompt.md")
    parser.add_argument(
        "--essay-id",
        default=None,
        help="Record ID override (default: sampled CSV ID, else demo-essay).",
    )
    parser.add_argument("--condition", default="demo")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the raw scorer record as JSON instead of the table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = DemoArgs(**vars(parser.parse_args(argv)))
    try:
        return asyncio.run(run(args))
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
