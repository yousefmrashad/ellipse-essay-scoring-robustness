"""Map essay IDs to anonymised IDs and back (demap).

Purpose: blinding for the held-out scoring run. The scorer receives
only anonymised IDs; the mapping file produced here is the key that
links them back to the original dataset IDs afterwards. The mapping
file must never be passed to, or read by, the scorer.

How it works:

* ``create`` reads original IDs from a CSV column, sorts them, then
  shuffles the sorted list with a seeded RNG and assigns sequential
  anonymised IDs (``anon-000001``, ``anon-000002``, ...). Because the
  IDs are sorted before shuffling, the mapping depends only on the
  set of IDs and the seed, not on input row order. Rerunning with the
  same input and seed reproduces the identical mapping file.
* ``map`` adds an ``anonymised_id`` column to a CSV.
* ``demap`` adds an ``original_id`` column to a CSV.
* ``map`` and ``demap`` also accept ``--ids`` for one-off lookups
  printed to stdout, without reading or writing a CSV.

Honest limitation: this is pseudonymisation for scorer blinding, not
anonymity. Anyone holding the mapping file, or the input IDs plus
the seed and this code, can recompute the mapping.

Examples, run from the repository root:

    python src/id_mapping.py create \
        --input data/ELLIPSE_Final_github_train.csv \
        --output mappings/train_id_map.csv

    python src/id_mapping.py map \
        --mapping mappings/train_id_map.csv \
        --input data/ELLIPSE_Final_github_train.csv \
        --output mappings/train_anon.csv

    python src/id_mapping.py demap \
        --mapping mappings/train_id_map.csv \
        --ids anon-000001
"""

import argparse
import csv
import random
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from models import CreateArgs, MapOrDemapArgs

DEFAULT_SEED = 42
DEFAULT_PREFIX = "anon-"
ANON_COLUMN = "anonymised_id"
ORIGINAL_COLUMN = "original_id"


def _check_ids(ids: Iterable[Any], source: str) -> list[str]:
    """Validate a list of IDs: non-empty, non-blank, unique."""
    ids = [str(value).strip() for value in ids]
    if not ids:
        raise ValueError(f"No IDs found in {source}.")
    blanks = [index + 1 for index, value in enumerate(ids) if not value]
    if blanks:
        raise ValueError(
            f"Blank IDs in {source} at data row(s) {blanks[:5]}"
            f"{'...' if len(blanks) > 5 else ''}."
        )
    seen = set()
    duplicates = []
    for value in ids:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    if duplicates:
        raise ValueError(
            f"Duplicate IDs in {source}: {duplicates[:5]}"
            f"{'...' if len(duplicates) > 5 else ''} "
            f"({len(duplicates)} duplicated value(s))."
        )
    return ids


def build_mapping(
    ids: Iterable[Any], seed: int = DEFAULT_SEED, prefix: str = DEFAULT_PREFIX
) -> list[dict[str, str]]:
    """Build anonymised ID rows for ``ids``.

    Returns a list of dicts with ``anonymised_id`` and ``original_id``
    keys, in anonymised ID order. Deterministic given the ID set,
    ``seed``, and ``prefix``.
    """
    if not prefix or prefix.strip() != prefix or "," in prefix or "\n" in prefix:
        raise ValueError(f"Invalid ID prefix: {prefix!r}.")
    checked = _check_ids(list(ids), "input IDs")
    shuffled = sorted(checked)
    random.Random(seed).shuffle(shuffled)
    width = max(6, len(str(len(shuffled))))
    return [
        {
            ANON_COLUMN: f"{prefix}{index:0{width}d}",
            ORIGINAL_COLUMN: original_id,
        }
        for index, original_id in enumerate(shuffled, start=1)
    ]


def save_mapping(rows: list[dict[str, str]], path: str | Path) -> Path:
    """Write mapping rows to ``path`` as CSV, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[ANON_COLUMN, ORIGINAL_COLUMN],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_mapping(path: str | Path) -> dict[str, str]:
    """Load a mapping file as an {anonymised_id: original_id} dict.

    Raises on missing columns, blank IDs, or duplicates in either
    column, so a corrupted key file fails loudly before scoring.
    """
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [c for c in (ANON_COLUMN, ORIGINAL_COLUMN) if c not in fieldnames]
        if missing:
            raise ValueError(
                f"Mapping file {path} is missing column(s) {missing}; "
                f"available columns are {fieldnames}."
            )
        rows = list(reader)
    anon_ids = _check_ids(
        [row.get(ANON_COLUMN) or "" for row in rows], f"{path} column {ANON_COLUMN}"
    )
    original_ids = _check_ids(
        [row.get(ORIGINAL_COLUMN) or "" for row in rows],
        f"{path} column {ORIGINAL_COLUMN}",
    )
    return dict(zip(anon_ids, original_ids))


def _lookup_all(
    ids: Iterable[Any], lookup: dict[str, str], kind: str
) -> list[str]:
    """Look up every ID, raising one aggregated error for unknowns."""
    targets = []
    unknown = []
    for value in ids:
        key = str(value).strip()
        if key in lookup:
            targets.append(lookup[key])
        else:
            unknown.append(key)
    if unknown:
        raise ValueError(
            f"{len(unknown)} unknown {kind} ID(s), showing first "
            f"{min(5, len(unknown))}: {unknown[:5]}."
        )
    return targets


def map_to_anonymised(ids: Iterable[Any], mapping: dict[str, str]) -> list[str]:
    """Map original IDs to anonymised IDs using an anon-to-original dict."""
    invert = {original: anon for anon, original in mapping.items()}
    return _lookup_all(ids, invert, "original")


def demap_to_original(ids: Iterable[Any], mapping: dict[str, str]) -> list[str]:
    """Map anonymised IDs back to original IDs."""
    return _lookup_all(ids, mapping, "anonymised")


def _read_csv(
    path: str | Path,
) -> tuple[list[str], list[dict[str, str | None]]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _require_columns(
    path: str | Path, fieldnames: list[str], required: list[str]
) -> None:
    missing = [column for column in required if column not in fieldnames]
    if missing:
        raise ValueError(
            f"Input {path} is missing column(s) {missing}; "
            f"available columns are {fieldnames}."
        )


def _ids_from_rows(
    rows: list[dict[str, str | None]], id_column: str, source: str
) -> list[str]:
    return _check_ids(
        [row.get(id_column) or "" for row in rows], f"{source} column {id_column}"
    )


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


def _cmd_create(args: CreateArgs) -> None:
    fieldnames, rows = _read_csv(args.input)
    _require_columns(args.input, fieldnames, [args.id_column])
    if args.limit is not None:
        rows = rows[: args.limit]
    ids = _ids_from_rows(rows, args.id_column, args.input)
    mapping_rows = build_mapping(ids, seed=args.seed, prefix=args.prefix)
    path = save_mapping(mapping_rows, args.output)
    print(
        f"Wrote {len(mapping_rows)} mappings -> {path} "
        f"(seed={args.seed}, prefix={args.prefix!r})"
    )


def _cmd_map_or_demap(args: MapOrDemapArgs, to_anonymised: bool) -> None:
    mapping = load_mapping(args.mapping)
    if to_anonymised:
        lookup = {original: anon for anon, original in mapping.items()}
        source_kind = "original"
    else:
        lookup = mapping
        source_kind = "anonymised"

    if args.ids is not None:
        ids = _check_ids(args.ids, "--ids")
        for source_id, target_id in zip(ids, _lookup_all(ids, lookup, source_kind)):
            print(f"{source_id}\t{target_id}")
        return

    if args.output is None:
        raise ValueError("--output is required when --input is used.")
    if args.input is None:
        raise ValueError("--input is required when --ids is not given.")
    fieldnames, rows = _read_csv(args.input)
    _require_columns(args.input, fieldnames, [args.id_column])
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.target_column in fieldnames:
        raise ValueError(
            f"Input {args.input} already has a {args.target_column!r} column; "
            f"refusing to overwrite it."
        )
    ids = _ids_from_rows(rows, args.id_column, args.input)
    targets = _lookup_all(ids, lookup, source_kind)
    for row, target in zip(rows, targets):
        row[args.target_column] = target
    path = _write_csv(args.output, fieldnames + [args.target_column], rows)
    verb = "Mapped" if to_anonymised else "Demapped"
    print(f"{verb} {len(rows)} rows -> {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser(
        "create", help="Build a mapping file from an input CSV ID column."
    )
    create.add_argument("--input", required=True, help="Input CSV with an ID column.")
    create.add_argument("--output", required=True, help="Mapping CSV to write.")
    create.add_argument("--id-column", default="text_id_kaggle")
    create.add_argument("--seed", type=int, default=DEFAULT_SEED)
    create.add_argument("--prefix", default=DEFAULT_PREFIX)
    create.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only use the first N rows (for validation samples).",
    )
    for name, help_text, default_id, default_target in (
        (
            "map",
            "Add anonymised IDs to a CSV, or look IDs up with --ids.",
            "text_id_kaggle",
            ANON_COLUMN,
        ),
        (
            "demap",
            "Add original IDs back to a CSV, or look IDs up with --ids.",
            ANON_COLUMN,
            ORIGINAL_COLUMN,
        ),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("--mapping", required=True, help="Mapping CSV from 'create'.")
        source = sub.add_mutually_exclusive_group(required=True)
        source.add_argument("--input", help="Input CSV to annotate.")
        source.add_argument(
            "--ids", nargs="+", help="One or more IDs to look up on stdout."
        )
        sub.add_argument(
            "--output",
            help="Annotated CSV to write (required with --input).",
        )
        sub.add_argument("--id-column", default=default_id)
        sub.add_argument("--target-column", default=default_target)
        sub.add_argument(
            "--limit",
            type=int,
            default=None,
            help="Only process the first N rows (for validation samples).",
        )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parsed = parser.parse_args(argv)
    fields = {key: value for key, value in vars(parsed).items() if key != "command"}
    try:
        if parsed.command == "create":
            _cmd_create(CreateArgs(**fields))
        else:
            _cmd_map_or_demap(
                MapOrDemapArgs(**fields), to_anonymised=parsed.command == "map"
            )
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
