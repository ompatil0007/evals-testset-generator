# Evals: Test-Set Generator from Production Logs

Turn production logs into a deduplicated, category-stratified regression test set and score candidate systems against it.

Built by [Om K. Patil](https://github.com/ompatil0007) as part of a six-project
AI Engineer skills series (RAG, Agents, LLMOps, Evals, Fine-tuning, Guardrails).

## Features
- Normalised dedupe of near-identical prompts
- Stratified sampling so rare intents survive
- Exact / contains / keyword-recall scoring
- Per-category pass rates + failure list
- Deterministic seed; fixtures labelled synthetic

## Run
```bash
python3 evals.py                      # demo
python3 -m unittest discover -s tests -v
```

No dependencies, no API keys, works offline. Python 3.10+.

## Honest scope
This is a focused, testable implementation of the core mechanics — not a
hosted product. Production swaps (neural embeddings, LLM planner/generator,
real datasets) are noted in the code where they belong. Any synthetic data or
estimated figures are labelled as such; no performance metrics are invented.

## License
MIT (c) 2026 Om K. Patil
