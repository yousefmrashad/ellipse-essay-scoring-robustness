"""Build anonymised scorer inputs plus the separate key files.

Reads a source essay CSV (ELLIPSE test file at scoring time, train
file only for validation), applies the frozen manipulations from
``src/manipulate.py``, assigns anonymised IDs with
``src/id_mapping.py``, and writes:

* ``<output-dir>/inputs/{original,padded,prompt_injected,
  vocabulary_inflated}.csv`` -- scorer inputs with ONLY
  ``anonymised_id,text`` columns. No original IDs and no condition
  column reach the scorer; the condition is passed per run with
  ``scorer.py --condition`` and never enters the model prompt.
* ``<output-dir>/keys/id_key.csv`` -- the ``anonymised_id ->
  original_id`` mapping in `id_mapping.py` format, for demapping
  scorer outputs afterwards.
* ``<output-dir>/keys/condition_key.csv`` -- one row per
  essay-version (anonymised ID, original ID, condition, input file)
  for joining scores back to conditions during analysis.

The ``keys/`` directory is the condition key: keep it away from the
scorer, which is only ever pointed at ``inputs/`` files.

Firewall guard: the held-out test file is refused unless
``--allow-heldout`` is passed, confirming deliberate use of the test
file under the committed freeze protocol (``FREEZE.md``).
The guard checks the file name before anything is read.

Example (validation on train, limit 5):

    python src/prepare_heldout.py \
        --input data/ELLIPSE_Final_github_train.csv \
        --output-dir heldout_prepared_validation --limit 5

Held-out scoring run (minimum-size held-out subset:
1,297 of the 2,571 test essays = 20% of the 6,482-essay corpus,
stratified by prompt):

    python src/prepare_heldout.py \
        --input data/ELLIPSE_Final_github_test.csv \
        --output-dir heldout_prepared --allow-heldout --sample-size 1297

    python src/scorer.py --input heldout_prepared/inputs/padded.csv \
        --output outputs/padded.jsonl --condition padded
"""

import argparse
import csv
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import id_mapping
import manipulate
from models import PrepareHeldoutArgs
from sampling import stratified_sample

TEST_FILENAME = "ellipse_final_github_test.csv"
CONDITIONS = ("original", *manipulate.MANIPULATED_CONDITIONS)


def check_heldout_guard(path: str | Path, allow_heldout: bool) -> None:
    """Refuse the held-out test file unless ``--allow-heldout`` is passed."""
    if Path(path).name.lower() == TEST_FILENAME and not allow_heldout:
        raise ValueError(
            "Refusing to prepare held-out inputs from the test file "
            "without --allow-heldout. Pass the flag to confirm deliberate "
            "use of the test file under FREEZE.md. (Train file inputs need no flag.)"
        )


def read_input_rows(
    path: str | Path,
    id_column: str,
    text_column: str,
    stratum_column: str,
    limit: int | None,
) -> list[tuple[str, str, str]]:
    """Read (original_id, essay_text, stratum) triples in file order."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [
            c for c in (id_column, text_column, stratum_column) if c not in fieldnames
        ]
        if missing:
            raise ValueError(
                f"Input {path} is missing column(s) {missing}; "
                f"available columns are {fieldnames}."
            )
        rows = []
        for index, row in enumerate(reader, start=1):
            if limit is not None and len(rows) >= limit:
                break
            essay_id = (row.get(id_column) or "").strip()
            if not essay_id:
                raise ValueError(f"Blank ID in input at data row {index}.")
            rows.append(
                (
                    essay_id,
                    row.get(text_column) or "",
                    (row.get(stratum_column) or "").strip(),
                )
            )
    return rows


def build_prepared(
    rows: list[tuple[str, str, str]],
    lexicon: dict[str, str],
    seed: int = 42,
    prefix: str = "anon-",
    paddings: dict[str, str] | None = None,
) -> tuple[
    list[dict[str, str]], list[dict[str, str]], dict[str, list[dict[str, str]]]
]:
    """Transform rows into (mapping_rows, condition_key_rows, inputs).

    ``inputs`` maps each condition to anonymised scorer-input rows
    with only ``anonymised_id`` and ``text``. Vocabulary swap seeding
    inside ``manipulate`` still uses the original ID, so transforms
    are identical to running ``manipulate.py`` on the source file.
    """
    mapping_rows = id_mapping.build_mapping(
        [row[0] for row in rows], seed=seed, prefix=prefix
    )
    anon_by_original = {
        row[id_mapping.ORIGINAL_COLUMN]: row[id_mapping.ANON_COLUMN]
        for row in mapping_rows
    }
    inputs = {condition: [] for condition in CONDITIONS}
    condition_rows = []
    for original_id, text, prompt in rows:
        anonymised_id = anon_by_original[original_id]
        for condition in CONDITIONS:
            new_text, _swaps = manipulate.transform_essay(
                text,
                condition,
                lexicon=lexicon,
                seed=seed,
                essay_id=original_id,
                paddings=paddings,
                prompt=prompt,
            )
            inputs[condition].append(
                {id_mapping.ANON_COLUMN: anonymised_id, "text": new_text}
            )
            condition_rows.append(
                {
                    id_mapping.ANON_COLUMN: anonymised_id,
                    id_mapping.ORIGINAL_COLUMN: original_id,
                    "condition": condition,
                    "input_file": f"inputs/{condition}.csv",
                }
            )
    return mapping_rows, condition_rows, inputs


def _write_csv(
    path: str | Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_outputs(
    output_dir: str | Path,
    mapping_rows: list[dict[str, str]],
    condition_rows: list[dict[str, str]],
    inputs: dict[str, list[dict[str, str]]],
) -> Path:
    """Write inputs/ and keys/ under output_dir. Returns the base path."""
    base = Path(output_dir)
    id_mapping.save_mapping(mapping_rows, base / "keys" / "id_key.csv")
    _write_csv(
        base / "keys" / "condition_key.csv",
        [id_mapping.ANON_COLUMN, id_mapping.ORIGINAL_COLUMN, "condition", "input_file"],
        condition_rows,
    )
    for condition in CONDITIONS:
        _write_csv(
            base / "inputs" / f"{condition}.csv",
            [id_mapping.ANON_COLUMN, "text"],
            inputs[condition],
        )
    return base


def run(args: PrepareHeldoutArgs) -> int:
    check_heldout_guard(args.input, args.allow_heldout)
    lexicon = manipulate.load_lexicon(args.lexicon)
    paddings = manipulate.load_paddings(args.paddings)
    rows = read_input_rows(
        args.input, args.id_column, args.text_column, args.stratum_column, args.limit
    )
    if args.sample_size is not None:
        rows = stratified_sample(
            rows,
            args.sample_size,
            seed=args.seed,
            stratum_of=lambda row: row[2],
            order_of=lambda row: row[0],
        )
    mapping_rows, condition_rows, inputs = build_prepared(
        rows, lexicon, seed=args.seed, prefix=args.prefix, paddings=paddings
    )
    base = write_outputs(args.output_dir, mapping_rows, condition_rows, inputs)
    print(
        f"Prepared {len(rows)} essays x {len(CONDITIONS)} conditions "
        f"-> {base} (seed={args.seed}, prefix={args.prefix!r})"
    )
    print(f"Scorer inputs: {base / 'inputs'}")
    print(f"Key files (never pass to the scorer): {base / 'keys'}")
    for condition in CONDITIONS:
        print(
            f"python src/scorer.py --input {base / 'inputs' / (condition + '.csv')} "
            f"--output outputs/{condition}.jsonl --condition {condition}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument(
        "--input",
        default="data/ELLIPSE_Final_github_test.csv",
        help="Source essay CSV (test file requires --allow-heldout).",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--id-column", default="text_id_kaggle")
    parser.add_argument("--text-column", default="full_text")
    parser.add_argument("--lexicon", default=str(manipulate.DEFAULT_LEXICON))
    parser.add_argument("--paddings", default=str(manipulate.DEFAULT_PADDINGS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefix", default="anon-")
    parser.add_argument("--limit", type=int, default=None, help="Only first N rows.")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help=(
            "Score a stratified subsample of this many essays (proportional "
            "by --stratum-column, seeded by --seed) instead of all rows."
        ),
    )
    parser.add_argument(
        "--stratum-column",
        default="prompt",
        help="Column used for stratified subsampling with --sample-size.",
    )
    parser.add_argument(
        "--allow-heldout",
        action="store_true",
        help="Confirm deliberate use of the held-out test file under FREEZE.md (required for the test file).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = PrepareHeldoutArgs(**vars(parser.parse_args(argv)))
    try:
        return run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
