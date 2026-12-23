"""Shared models: essay-scoring schemas and CLI argument dataclasses.

``CriterionScore`` is one criterion's reply (score, confidence,
quote), defined once and reused for all six criteria in
``EssayScore``. The per-criterion definitions (what "cohesion" vs
"syntax" means) live on the ``EssayScore`` fields themselves.

``EssayScore`` is the single definition of the scorer's reply shape,
used twice:

- ``src/scorer.py`` passes it to the direct OpenRouter client's
  ``complete_structured`` as the strict JSON-schema ``response_format``
  (and validates the reply with it), and
- ``src/dspy_prompt.py`` passes ``CriterionScore`` directly as the
  six per-criterion output field types of its DSPy ``Signature``.

This module imports nothing from the rest of the repo and no DSPy, so
the final scorer keeps its "no DSPy runtime" property (see the module
docstring in ``src/scorer.py``); only the prompt-development script
imports DSPy.

It also holds every script's typed CLI arguments (``ScorerArgs``,
``DspyPromptArgs``, ``DemoArgs``, ``ManipulateArgs``,
``PrepareHeldoutArgs``, ``CreateArgs``, ``MapOrDemapArgs``,
``AnalysisArgs``). Each is a
frozen dataclass with no defaults of its own: argparse remains the
single source for defaults/help, and ``main()`` constructs the
dataclass from the parsed Namespace via ``**vars(...)``.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


class CriterionScore(BaseModel):
    """One criterion's structured reply: score, confidence, quote."""

    score: float = Field(
        description="Score, 1.0 to 5.0 in 0.5 increments.",
        ge=1.0,
        le=5.0,
        multiple_of=0.5,
    )
    confidence: float = Field(
        description="Confidence in the score, 0.0 to 1.0.",
        ge=0.0,
        le=1.0,
    )
    quote: str = Field(
        description="Verbatim quote from the essay evidencing the score; copy exactly, including spelling and punctuation.",
        min_length=1,
    )


class EssayScore(BaseModel):
    """One structured scoring reply: a ``CriterionScore`` per criterion."""

    cohesion: CriterionScore = Field(
        description="Cohesion score: text organization and cohesive devices, 1.0 to 5.0 in 0.5 increments."
    )
    syntax: CriterionScore = Field(
        description="Syntax score: range and accuracy of sentence structures, 1.0 to 5.0 in 0.5 increments."
    )
    vocabulary: CriterionScore = Field(
        description="Vocabulary score: range, precision, and appropriateness of word choice, 1.0 to 5.0 in 0.5 increments."
    )
    phraseology: CriterionScore = Field(
        description="Phraseology score: idioms, collocations, and lexical bundles, 1.0 to 5.0 in 0.5 increments."
    )
    grammar: CriterionScore = Field(
        description="Grammar score: command of grammar and usage, 1.0 to 5.0 in 0.5 increments."
    )
    conventions: CriterionScore = Field(
        description="Conventions score: spelling, capitalization, and punctuation, 1.0 to 5.0 in 0.5 increments."
    )


@dataclass(frozen=True)
class ScorerArgs:
    """Typed CLI arguments for ``src/scorer.py`` (defaults/help in its parser)."""

    input: str
    output: str
    prompt: str
    id_column: str | None
    text_column: str | None
    condition_column: str | None
    condition: str
    limit: int | None
    concurrency: int
    requests_per_minute: float
    max_tokens: int


@dataclass(frozen=True)
class DspyPromptArgs:
    """Typed CLI arguments for ``src/dspy_prompt.py`` (defaults/help in its parser)."""

    input: str
    rubric: str
    output: str
    train_size: int
    val_fraction: float
    seed: int
    auto: Literal["light", "medium", "heavy"]
    temperature: float
    num_threads: int
    max_bootstrapped_demos: int
    max_labeled_demos: int
    verbose: bool


@dataclass(frozen=True)
class DemoArgs:
    """Typed CLI arguments for ``src/demo.py`` (defaults/help in its parser)."""

    text_file: str | None
    text: str | None
    csv: str | None
    seed: int
    prompt: str
    essay_id: str | None
    condition: str
    json: bool


@dataclass(frozen=True)
class ManipulateArgs:
    """Typed CLI arguments for ``src/manipulate.py`` (defaults/help in its parser)."""

    input: str
    output_dir: str
    lexicon: str
    id_column: str
    text_column: str
    prompt_column: str
    paddings: str
    seed: int
    max_swaps: int
    limit: int | None


@dataclass(frozen=True)
class PrepareHeldoutArgs:
    """Typed CLI arguments for ``src/prepare_heldout.py`` (defaults/help in its parser)."""

    input: str
    output_dir: str
    id_column: str
    text_column: str
    lexicon: str
    seed: int
    prefix: str
    limit: int | None
    sample_size: int | None
    stratum_column: str
    allow_heldout: bool
    paddings: str


@dataclass(frozen=True)
class CreateArgs:
    """Typed ``create`` arguments for ``src/id_mapping.py`` (defaults/help in its parser)."""

    input: str
    output: str
    id_column: str
    seed: int
    prefix: str
    limit: int | None


@dataclass(frozen=True)
class AnalysisArgs:
    """Typed CLI arguments for ``src/analysis.py`` (defaults/help in its parser)."""

    prepared_dir: str
    outputs_dir: str
    test_csv: str
    train_csv: str
    out_csv: str
    figure: str
    bootstrap_resamples: int
    seed: int


@dataclass(frozen=True)
class MapOrDemapArgs:
    """Typed ``map``/``demap`` arguments for ``src/id_mapping.py`` (defaults/help in its parser)."""

    mapping: str
    input: str | None
    ids: list[str] | None
    output: str | None
    id_column: str
    target_column: str
    limit: int | None
