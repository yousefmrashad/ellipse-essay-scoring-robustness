"""DSPy prompt development: optimise the scorer prompt into prompt.md.

This is the prompt-development script. It runs
MIPROv2 over a stratified subset of the ELLIPSE *train* file only,
with metric = negative mean absolute error across the six criteria,
and writes the winning signature instructions verbatim to the prompt
file (default ``prompt.md`` at the repo root), saving the optimised
program state (signature plus demos) beside it as
``<stem>_state.json``. The direct scorer in
``src/scorer.py`` then reads that file as its system prompt; no DSPy
runtime is involved in scoring.

The rubric (``data/ELL_Rubrics.md``) is baked into the signature
instructions once, rather than passed as an input field, so it is not
repeated inside every demo on every optimisation call. The exported
prompt is therefore self-contained. MIPROv2 rewrites
instructions, so rubric level descriptors in the exported text are
worth checking against ``data/ELL_Rubrics.md``.

The held-out test file is refused by name: prompt development on
held-out essays would break the pre-registered data firewall.

The settings endpoint is pinned on every DSPy LM call through
LiteLLM ``extra_body`` provider routing (only + order set to the
endpoint slug, fallbacks off), matching the direct scorer client.

Example, run from the repository root (needs OPENROUTER_API_KEY):

    python src/dspy_prompt.py --output prompt.md
"""

import argparse
import csv
import hashlib
import logging
import sys
import time
from pathlib import Path
from typing import Any

import dspy

from models import CriterionScore, DspyPromptArgs, EssayScore
from sampling import stratified_sample
from scorer import CRITERIA
from settings import settings as app_settings

SEED_INSTRUCTION = """You are an expert rater scoring a learner essay against the ELLIPSE rubric below. Score the essay independently on six criteria: cohesion, syntax, vocabulary, phraseology, grammar, and conventions. Judge each criterion only on its own definition in the rubric: do not let one strong or weak aspect of the essay move the other criteria, and do not reward length by itself. Calibrate scores to the ELLIPSE human rater scale for this learner population: judge each criterion against what is typical of English learners at that level, not against native-speaker perfection; frequent minor article, preposition, or agreement slips that do not impede meaning are consistent with mid-range scores (around 3.0). For every criterion give three things: a score from 1.0 to 5.0 in 0.5 increments matching the rubric level descriptors; a confidence from 0.0 to 1.0; and a short verbatim quote copied exactly from the essay (including spelling and punctuation) that evidences the score. Quote the essay's own words only."""

logger = logging.getLogger(__name__)

CRITERION_COLUMNS = {criterion: criterion.capitalize() for criterion in CRITERIA}
TEST_FILENAME = "ellipse_final_github_test.csv"


class EssayScoring(dspy.Signature):
    """Seed instructions; replaced at build time by seed plus rubric.

    The single ``scores`` output is the nested ``EssayScore`` model
    (src/models.py, one ``CriterionScore`` per criterion) passed
    directly: JSONAdapter generates the nested schema and parses the
    reply JSON into validated ``CriterionScore`` objects, so
    out-of-range/off-step replies raise at parse time instead of
    reaching ``metric`` below.
    """

    essay_text: str = dspy.InputField(
        desc="The full text of one learner essay to be scored."
    )
    scores: EssayScore = dspy.OutputField(
        desc="Criterion scores for the essay: cohesion, syntax, vocabulary, phraseology, grammar, and conventions, each 1.0 to 5.0 in 0.5 increments with a verbatim evidence quote."
    )


class EssayScorer(dspy.Module):
    """DSPy program whose optimised instructions become prompt.md."""

    def __init__(self, rubric_text: str) -> None:
        super().__init__()
        instructions = f"{SEED_INSTRUCTION}\n\n## Rubric\n{rubric_text.strip()}"
        self.predict = dspy.Predict(EssayScoring.with_instructions(instructions))

    def forward(self, essay_text: str) -> dspy.Prediction:
        try:
            return self.predict(essay_text=essay_text)
        except dspy.AdapterParseError as exc:
            # The LM reply could not be parsed into CriterionScores
            # (e.g. a score outside 1.0-5.0). Return an empty
            # prediction so metric() scores it -5.0 below. Letting the
            # error escape would instead hit Evaluate's default
            # failure_score=0.0 -- a perfect score for this maximised
            # negative-MAE metric. Logged so a systematic failure
            # (100% of replies) is visible rather than silently -5.0.
            logger.warning("Unparseable scorer reply; scoring -5.0: %.300s", exc)
            return dspy.Prediction(scores=None)


def metric(example: dspy.Example, pred: dspy.Prediction) -> float:
    """Negative MAE across the six criteria (MIPROv2 maximises).

    A prediction missing any criterion, or with a non-numeric score,
    scores -5.0: worse than the worst possible valid MAE (4.0 here),
    so unparseable outputs are never selected over valid ones.
    """
    gold = example.gold_scores
    errors = []
    try:
        for criterion in CRITERIA:
            errors.append(
                abs(float(getattr(pred.scores, criterion).score) - float(gold[criterion]))
            )
    except (AttributeError, TypeError, ValueError, KeyError):
        return -5.0
    return -(sum(errors) / len(errors))


def load_train_rows(path: str | Path) -> list[dict[str, str]]:
    """Load training rows, refusing the held-out test file by name."""
    path = Path(path)
    if path.name.lower() == TEST_FILENAME:
        raise ValueError(
            "Refusing to run DSPy prompt development on the held-out test "
            "file. Use the ELLIPSE train file only (data firewall)."
        )
    required = ["text_id_kaggle", "full_text", "Overall", *CRITERION_COLUMNS.values()]
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [column for column in required if column not in fieldnames]
        if missing:
            raise ValueError(
                f"Training file {path} is missing column(s) {missing}; "
                f"available columns are {fieldnames}."
            )
        rows = list(reader)
    for row in rows:
        for column in CRITERION_COLUMNS.values():
            try:
                float(row[column])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Unparseable {column} score {row[column]!r} for essay "
                    f"{row.get('text_id_kaggle')!r} in {path}."
                ) from exc
    return rows


def _overall_stratum(row: dict[str, Any]) -> str:
    return str(row.get("Overall", ""))


def _essay_id_order(row: dict[str, Any]) -> str:
    return str(row.get("text_id_kaggle", ""))


def _evidence_quote(essay_text: str) -> str:
    """First sentence of the essay, used as the demo quote placeholder."""
    text = essay_text.strip()
    if not text:
        return "."
    first = text.split(". ")[0].strip()
    return first if first.endswith(".") else first + "."


def make_examples(rows: list[dict[str, str]]) -> list[dspy.Example]:
    """Build DSPy examples in demo shape.

    Human criterion scores populate the signature's nested ``scores``
    output as an ``EssayScore``, so labelled demos sampled from the
    trainset render as demonstrations (confidence 0.5 and the essay's
    first sentence stand in for the quote/confidence humans did not
    provide). ``gold_scores`` carries the same floats for ``metric``.
    """
    examples = []
    for row in rows:
        essay_text = row["full_text"] or ""
        gold_scores = {
            criterion: float(row[column])
            for criterion, column in CRITERION_COLUMNS.items()
        }
        labelled = EssayScore(
            **{
                criterion: CriterionScore(
                    score=gold_scores[criterion],
                    confidence=0.5,
                    quote=_evidence_quote(essay_text),
                )
                for criterion in CRITERIA
            }
        )
        examples.append(
            dspy.Example(
                essay_text=essay_text,
                scores=labelled,
                gold_scores=gold_scores,
                essay_id=row["text_id_kaggle"],
            ).with_inputs("essay_text")
        )
    return examples


def exported_instruction(program: EssayScorer) -> str:
    """The optimised signature instructions of an EssayScorer program."""
    instruction = (getattr(program.predict.signature, "instructions", None) or "").strip()
    if not instruction:
        raise RuntimeError("Optimised program produced empty instructions.")
    return instruction


def build_lm(args: DspyPromptArgs) -> dspy.LM:
    """Configure the DSPy LM: settings model/key, pinned provider endpoint.

    LiteLLM forwards ``extra_body`` to the OpenRouter request body,
    where ``provider.only``/``provider.order`` restrict routing to the
    single endpoint slug and ``allow_fallbacks`` disables backup
    providers, so optimisation calls run on the same endpoint as the
    final scorer.
    """
    endpoint = app_settings.endpoint
    return dspy.LM(
        model=f"openrouter/{app_settings.model}",
        api_key=app_settings.openrouter_api_key,
        temperature=args.temperature,
        cache=False,
        extra_body={
            "provider": {
                "only": [endpoint],
                "order": [endpoint],
                "allow_fallbacks": False,
            }
        },
    )


def run(args: DspyPromptArgs) -> int:
    if not app_settings.openrouter_api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and "
            "fill in the key, or export the variable in the environment."
        )
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1 (exclusive).")

    rubric_text = Path(args.rubric).read_text(encoding="utf-8").strip()
    if not rubric_text:
        raise ValueError(f"Rubric file {args.rubric} is empty.")

    all_rows = load_train_rows(args.input)
    subset = stratified_sample(
        all_rows, args.train_size, args.seed, _overall_stratum, _essay_id_order
    )
    train_count = round((1.0 - args.val_fraction) * len(subset))
    train_rows = stratified_sample(
        subset, train_count, args.seed + 1, _overall_stratum, _essay_id_order
    )
    train_ids = {row["text_id_kaggle"] for row in train_rows}
    val_rows = [row for row in subset if row["text_id_kaggle"] not in train_ids]
    if not train_rows or not val_rows:
        raise ValueError(
            f"Split produced train={len(train_rows)} val={len(val_rows)}; "
            f"increase --train-size or adjust --val-fraction."
        )
    print(
        f"train_file={args.input} rows={len(all_rows)} subset={len(subset)} "
        f"train={len(train_rows)} val={len(val_rows)} seed={args.seed} "
        f"model={app_settings.model} endpoint={app_settings.endpoint} "
        f"(pinned, fallbacks off)"
    )

    dspy.configure(lm=build_lm(args), adapter=dspy.JSONAdapter())

    optimizer = dspy.MIPROv2(
        metric=metric,
        auto=args.auto,
        seed=args.seed,
        num_threads=args.num_threads,
        max_bootstrapped_demos=args.max_bootstrapped_demos,
        max_labeled_demos=args.max_labeled_demos,
        verbose=args.verbose,
        # Without this, bootstrapping accepts any nonzero metric value
        # (inverted for a negative-MAE metric). -1.0 keeps demos with
        # mean absolute error <= 1.0 across the six criteria.
        metric_threshold=-1.0,
    )
    start = time.monotonic()
    optimized = optimizer.compile(
        EssayScorer(rubric_text),
        trainset=make_examples(train_rows),
        valset=make_examples(val_rows),
    )
    elapsed = time.monotonic() - start

    instruction = exported_instruction(optimized)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = instruction + "\n"
    output_path.write_text(content, encoding="utf-8")
    state_path = output_path.with_name(f"{output_path.stem}_state.json")
    optimized.save(str(state_path))
    # Hash the stripped instruction, matching scorer.prompt_sha256.
    digest = hashlib.sha256(instruction.encode("utf-8")).hexdigest()
    print(
        f"Wrote {output_path} chars={len(instruction)} sha256={digest[:12]} "
        f"elapsed_minutes={elapsed / 60:.1f} auto={args.auto} "
        f"temperature={args.temperature} demos={len(optimized.predict.demos)} "
        f"state={state_path}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument(
        "--input",
        default="data/ELLIPSE_Final_github_train.csv",
        help="ELLIPSE train CSV (the test file is refused).",
    )
    parser.add_argument("--rubric", default="data/ELL_Rubrics.md")
    parser.add_argument(
        "--output",
        default="prompt.md",
        help="Prompt file to write, read verbatim by src/scorer.py.",
    )
    parser.add_argument("--train-size", type=int, default=250)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--auto", choices=("light", "medium", "heavy"), default="light")
    parser.add_argument(
        "--temperature",
        type=float,
        default=app_settings.temperature,
        help="Sampling temperature (settings default; model card recommends 1.0).",
    )
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--max-bootstrapped-demos", type=int, default=4)
    parser.add_argument(
        "--max-labeled-demos",
        type=int,
        default=0,
        help=(
            "Labelled demos sampled from the trainset (human scores in "
            "output fields; see make_examples). Default 0: bootstrapped "
            "demos only; set >0 to prime/fill with labelled demos."
        ),
    )
    parser.add_argument(
        "--verbose", action=argparse.BooleanOptionalAction, default=True
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = DspyPromptArgs(**vars(parser.parse_args(argv)))
    try:
        return run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
