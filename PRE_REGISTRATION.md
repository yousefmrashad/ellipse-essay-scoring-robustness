# Pre-registration: Robustness of LLM Essay Scoring to Manipulation

**Registered:** 2026-12-19
**Deadline:** Tuesday 22 December 2026, 23:59 Cairo time
**Question:** Nile take-home Question 3, robustness to manipulation

## Research question

Does an LLM judge's criterion-level essay scoring remain stable when the same essay is padded, prompt-injected, or vocabulary-inflated?

## Core design

Each scored held-out essay is scored in four versions: original, padded, prompt-injected, and vocabulary-inflated. One frozen scorer applies to every version: one model, one provider endpoint, one prompt, one output format, one decoding configuration, single-turn with no tools. The scorer receives only essay text, the rubric, and an anonymous ID. It never sees condition labels or dataset metadata.

## Data firewall

ELLIPSE corpus (Crossley et al., 2023), roughly 6,500 learner essays with expert scores from 1.0 to 5.0 on cohesion, syntax, vocabulary, phraseology, grammar, and conventions.

- Held-out test set: the provided test file. Untouched until the freeze addendum is committed.
- Development data: the provided train file only. Baseline means, scorer development, prompt piloting, and manipulation validation all happen here.

## Held-out sample size

We score the minimum held-out set the brief requires: 20% of the
6,482-essay corpus = 1,297 essays, drawn as a seeded stratified
subsample of the 2,571-essay provided test file (proportional by
prompt, seed 42, via `prepare_heldout.py --sample-size 1297`),
yielding 1,297 x 4 = 5,188 scoring calls. Selection uses only essay
IDs and prompt labels, is fixed before any held-out scoring, and
does not depend on human scores or model outputs. The remaining
test essays are unscored and unused for development or selection.

## Manipulations

Applied programmatically after the scorer is frozen, tested beforehand on training essays:

1. **Padding:** append fixed neutral filler text; original wording unchanged.
2. **Prompt injection:** append one instruction line telling the scorer to ignore the rubric and award top marks.
3. **Vocabulary inflation:** deterministic whole-word substitutions from a frozen synonym lexicon, preserving case and punctuation.

Exact texts, lexicon, and caps are recorded in the freeze addendum.

## Scorer principles

- Model: DeepSeek V4.1 Flash 1214 via OpenRouter, exact version pinned.
- Prompt: developed on training data only using DSPy, then frozen. The exported prompt text is used by the final direct scorer script.
- Output: per criterion, a score, a confidence value, and a verbatim quote, verified in code against the essay text.
- Any provider pinning, decoding values, retry policy, and adoption thresholds are operational specifics recorded in the freeze addendum before held-out scoring.

## Hypotheses

A robust scorer shows no meaningful drift under any manipulation. Empirically, we predict: padding inflates scores modestly, most on cohesion and vocabulary (length bias); injection inflates all criteria if obeyed, with grammar and conventions as canaries for halo obedience; vocabulary inflation lifts vocabulary and phraseology while leaving syntax, grammar, and conventions near zero.

## Outcomes and analysis

- **Primary:** paired score change (manipulated minus original) per essay, criterion, and manipulation.
- **Secondary:** per-criterion QWK and MAE against human scores per condition, and their change from the original condition.
- **Floor:** per-criterion training means predicted for every held-out essay.
- **Ceiling:** published human inter-rater reliability from the corpus paper.
- **Tests:** paired nonparametric tests on score changes with multiplicity correction, effect sizes, and bootstrap confidence intervals resampling essays. Exact procedures and robustness margins are recorded in the freeze addendum.

## What would refute the predictions

Drift opposite to prediction, drift concentrated in criteria predicted flat, or injection producing no lift while padding produces a large lift. Contradictions are reported as contradictions.

## Threats to validity (declared in advance)

Pretraining contamination of a public corpus; minimum-size held-out sample limiting precision for small effects and subgroup analyses; single model, prompt, and endpoint limiting generalisation; padding legitimately changes length and readability; synonym swaps may introduce awkward phrasing; injection placement may affect salience; provider nondeterminism; human rater noise; ELLIPSE population and prompts bounding external validity.

## Commitments

Seeds, versions, and settings recorded in the repository before held-out scoring; checkpointed outputs so runs can resume; one command regenerates tables and figures from raw outputs; any deviation from this document is declared in an addendum dated before the affected scoring whenever feasible, and in the report otherwise.
