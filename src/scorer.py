"""Direct essay scorer: reads prompt.md, writes checkpointed JSONL.

The system prompt is the verbatim contents of the prompt file
(default ``prompt.md`` at the repo root), which is the instruction
exported by ``src/dspy_prompt.py`` after MIPROv2 optimisation. That
file is self-contained (optimised instruction plus rubric), so this
scorer needs no separate rubric argument. There is deliberately no
DSPy import here: the final scoring path is a direct OpenRouter call
through ``src/openrouter_client.py``.

One structured call per essay-version returns per criterion a score
(1.0-5.0 in 0.5 steps), a confidence (0.0-1.0), and a verbatim quote;
quotes are verified against the essay text with
``src/quote_check.py`` and recorded per criterion. Every result is
appended to the output JSONL file and flushed immediately, so a
crashed run resumes by skipping essay-versions whose last record has
status ``ok`` (``missing`` records are retried on the next run and
the later line wins when the file is read back by key).

Limit: the OpenRouter client does not expose reasoning effort,
and ``complete_structured`` does not return per-call token usage. Temperature and the pinned
provider endpoint from settings are sent on every request and
recorded per record (temperature still has no effect in thinking
mode, per DeepSeek's API docs).

Input CSVs are accepted in the shapes this repo already produces:
ELLIPSE files (``text_id_kaggle`` / ``full_text``), manipulated files
from ``src/manipulate.py`` (``essay_id`` / ``condition`` / ``text``),
or anonymised files (``anonymised_id`` / ``full_text``). Columns are
auto-detected in that order and can be overridden explicitly.

Examples, run from the repository root:

    python src/scorer.py --input data/ELLIPSE_Final_github_train.csv \
        --output outputs/train_scores.jsonl --limit 30

    python src/scorer.py --input heldout_prepared/inputs/padded.csv \
        --output outputs/padded.jsonl --condition padded
"""

import argparse
import asyncio
import csv
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from models import EssayScore, ScorerArgs
from openrouter_client import LlmError, OpenRouterClient, TokenBucket
from quote_check import quote_validity
from settings import settings

CRITERIA = (
    "cohesion",
    "syntax",
    "vocabulary",
    "phraseology",
    "grammar",
    "conventions",
)

DEFAULT_PROMPT = "prompt.md"


def load_prompt(path: str | Path) -> str:
    """Read the prompt file verbatim (outer whitespace stripped)."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Prompt file {path} is empty.")
    return text


def prompt_sha256(prompt_text: str) -> str:
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


def build_messages(
    prompt_text: str, essay_id: str | None, essay_text: str
) -> list[dict[str, str]]:
    """System prompt is prompt.md verbatim; user message is ID plus essay."""
    user = f"Essay ID: {essay_id}\n\n{essay_text}" if essay_id else essay_text
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": user},
    ]


async def score_one(
    client: OpenRouterClient,
    prompt_text: str,
    digest: str,
    essay_id: str,
    condition: str,
    essay_text: str,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Score one essay-version. Transport/validation failures are
    recorded as status ``missing`` instead of aborting the batch."""
    record = {
        "essay_id": essay_id,
        "condition": condition,
        "status": "missing",
        "scores": None,
        "quote_valid": None,
        "model": settings.model,
        "endpoint": settings.endpoint,
        "temperature": settings.temperature,
        "max_tokens": max_tokens,
        "prompt_sha256": digest,
        "elapsed_seconds": None,
        "error": None,
    }
    if not essay_text or not essay_text.strip():
        record["error"] = "empty essay text"
        record["elapsed_seconds"] = 0.0
        return record
    start = time.monotonic()
    try:
        result = await client.complete_structured(
            build_messages(prompt_text, essay_id, essay_text),
            EssayScore,
            temperature=settings.temperature,
            max_tokens=max_tokens,
        )
    except LlmError as exc:
        record["error"] = str(exc)
    else:
        scores = result.model_dump()
        record["scores"] = scores
        record["quote_valid"] = quote_validity(
            {criterion: scores[criterion]["quote"] for criterion in CRITERIA},
            essay_text,
        )
        record["status"] = "ok"
    record["elapsed_seconds"] = round(time.monotonic() - start, 3)
    return record


def record_key(record: dict[str, Any]) -> tuple[Any, Any]:
    return (record.get("essay_id"), record.get("condition"))


def load_completed(path: str | Path) -> dict[tuple[Any, Any], dict[str, Any]]:
    """Read a checkpoint JSONL file into {key: last record} by key."""
    completed = {}
    path = Path(path)
    if not path.exists():
        return completed
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = record_key(record)
            except (json.JSONDecodeError, AttributeError) as exc:
                raise ValueError(
                    f"Malformed checkpoint record at {path}:{lineno}: {exc}"
                ) from exc
            if key[0] is None or key[1] is None:
                raise ValueError(
                    f"Checkpoint record at {path}:{lineno} lacks essay_id/condition."
                )
            completed[key] = record
    return completed


def _pick_column(
    fieldnames: Sequence[str],
    explicit: str | None,
    candidates: tuple[str, ...],
    label: str,
) -> str:
    if explicit:
        if explicit not in fieldnames:
            raise ValueError(
                f"Input is missing the explicit {label} column {explicit!r}; "
                f"available columns are {fieldnames}."
            )
        return explicit
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
    raise ValueError(
        f"Input has no {label} column (looked for {candidates}); "
        f"available columns are {fieldnames}."
    )


def read_rows(
    path: str | Path,
    id_column: str | None,
    text_column: str | None,
    condition_column: str | None,
    default_condition: str,
    limit: int | None,
) -> list[tuple[str, str, str]]:
    """Read (essay_id, condition, text) triples in file order."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        id_col = _pick_column(
            fieldnames, id_column, ("essay_id", "text_id_kaggle", "anonymised_id"), "ID"
        )
        text_col = _pick_column(fieldnames, text_column, ("full_text", "text"), "text")
        cond_col = (
            _pick_column(fieldnames, condition_column, ("condition",), "condition")
            if condition_column or "condition" in fieldnames
            else None
        )
        rows = []
        for index, row in enumerate(reader, start=1):
            if limit is not None and len(rows) >= limit:
                break
            essay_id = (row.get(id_col) or "").strip()
            if not essay_id:
                raise ValueError(f"Blank ID in input at data row {index}.")
            condition = (
                (row.get(cond_col) or "").strip() if cond_col else default_condition
            ) or default_condition
            rows.append((essay_id, condition, row.get(text_col) or ""))
    return rows


def _open_for_append(path: str | Path) -> TextIO:
    """Open the checkpoint file for appending. Called via ``asyncio.to_thread``."""
    return open(path, "a", encoding="utf-8")


def _append_record(handle: TextIO, record: dict[str, Any]) -> None:
    """Append one checkpoint record and flush. Called via ``asyncio.to_thread``."""
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


async def run(args: ScorerArgs) -> int:
    prompt_text = load_prompt(args.prompt)
    digest = prompt_sha256(prompt_text)
    if not settings.openrouter_api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and "
            "fill in the key, or export the variable in the environment."
        )
    rows = read_rows(
        args.input,
        args.id_column,
        args.text_column,
        args.condition_column,
        args.condition,
        args.limit,
    )
    completed = load_completed(args.output)
    pending = [
        row for row in rows if completed.get((row[0], row[1]), {}).get("status") != "ok"
    ]
    skipped = len(rows) - len(pending)
    print(
        f"prompt={args.prompt} sha256={digest[:12]} model={settings.model} "
        f"endpoint={settings.endpoint} (pinned, fallbacks off) "
        f"temperature={settings.temperature} rows={len(rows)} skipped={skipped} "
        f"to_score={len(pending)} concurrency={args.concurrency} "
        f"requests_per_minute={args.requests_per_minute}"
    )
    if not pending:
        print("Nothing to score; checkpoint already complete.")
        return 0

    limiter = None
    if args.requests_per_minute and args.requests_per_minute > 0:
        limiter = TokenBucket(
            capacity=args.requests_per_minute,
            refill_per_second=args.requests_per_minute / 60,
        )
    client = OpenRouterClient(
        api_key=settings.openrouter_api_key,
        model=settings.model,
        limiter=limiter,
        title="ELLIPSE essay scorer",
        provider_endpoint=settings.endpoint,
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    async def bounded(
        essay_id: str, condition: str, essay_text: str
    ) -> dict[str, Any]:
        async with semaphore:
            return await score_one(
                client,
                prompt_text,
                digest,
                essay_id,
                condition,
                essay_text,
                max_tokens=args.max_tokens if args.max_tokens > 0 else None,
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"ok": 0, "missing": 0}
    tasks = [asyncio.create_task(bounded(*row)) for row in pending]
    handle = None
    try:
        handle = await asyncio.to_thread(_open_for_append, output_path)
        for done, coro in enumerate(asyncio.as_completed(tasks), start=1):
            record = await coro
            await asyncio.to_thread(_append_record, handle, record)
            counts[record["status"]] += 1
            if record["status"] != "ok" or done % 25 == 0 or done == len(pending):
                print(
                    f"[{done}/{len(pending)}] {record['essay_id']} "
                    f"{record['condition']} {record['status']}"
                    + (f" error={record['error']}" if record["error"] else ""),
                    flush=True,
                )
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if handle is not None:
            await asyncio.to_thread(handle.close)
        await client.aclose()
    print(f"Done. ok={counts['ok']} missing={counts['missing']} skipped={skipped}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument(
        "--input", required=True, help="Input CSV (see module docstring)."
    )
    parser.add_argument(
        "--output", required=True, help="Checkpoint/output JSONL file (appended to)."
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help=f"Prompt file written by the DSPy script (default: {DEFAULT_PROMPT}).",
    )
    parser.add_argument(
        "--id-column", default=None, help="Override ID column auto-detection."
    )
    parser.add_argument(
        "--text-column", default=None, help="Override text column auto-detection."
    )
    parser.add_argument(
        "--condition-column",
        default=None,
        help="Override condition column auto-detection.",
    )
    parser.add_argument(
        "--condition",
        default="original",
        help="Condition label when the input has no condition column.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only first N rows.")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--requests-per-minute", type=float, default=0.0)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Max completion tokens per call (0 = no cap sent).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = ScorerArgs(**vars(parser.parse_args(argv)))
    if args.concurrency < 1:
        parser.exit(2, "error: --concurrency must be at least 1.\n")
    try:
        return asyncio.run(run(args))
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
