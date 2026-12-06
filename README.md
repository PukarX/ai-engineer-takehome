# Pulse Fitness Nepal — multilingual reply engine

A small, deterministic support-reply and lead-capture library for the take-home assessment. It answers from the supplied kb/ only, captures customer details, and refuses unsupported questions.

**Runtime:** Python 3.10+ · standard library only · no API key, model server, database, or network access required.

## Run it

From this directory:

    python3 -m unittest discover -s tests -v
    python3 evaluate.py

evaluate.py runs all 60 records through the new engine, audits lead fields and evidence, and compares the result with the committed baseline mock run in results/baseline_outputs.jsonl.

To regenerate the baseline artifact:

    python baseline.py --mock
    python evaluate.py

The measured outputs are committed under results/:
- baseline_outputs.jsonl — original implementation, offline mock mode
- optimized_outputs.jsonl — deterministic engine
- evaluation_report.json — same-harness before/after metrics and methodology

## Design

    Inbound message
       |-----------------------------|
       v                             v
    Script + intent              Lead extraction
       |                             |
    BM25 + Nepali aliases        Name / mobile / branch validation
       |
    Relevant KB evidence?
       | Yes                     | No / unsupported
       v                         v
    Extractive reply            Explicit refusal
       |                         |
       |-------------------------|
                  v
           Structured response

- **Retrieval:** local BM25 over the 25 supplied Markdown files, with tenant-specific aliases and bilingual document pairing.
- **Answering:** extractive source paragraphs only. No unsupported price, policy, or account claim is generated.
- **Refusal:** explicit out-of-scope/account-specific checks plus a retrieval confidence floor.
- **Lead capture:** deterministic name patterns, Nepali/English spoken-digit parsing, Devanagari digit normalization, emoji/separator-tolerant mobile parsing, and branch canonicalization.
- **History:** lead extraction uses the current customer message only. Bot turns are not scanned, preventing the business's own phone number from becoming a customer lead.
- **Usage:** per-step counters are returned in each engine result. All model calls and model tokens are zero.

## Project map

| Path | Purpose |
|---|---|
| engine.py | Retrieval, reply, lead extraction, and usage accounting |
| evaluate.py | Reproducible baseline/optimized evaluation |
| tests/ | Unit and full-dataset acceptance tests |
| kb/ | The only business source of truth |
| eval/label_overrides.json | Transparent corrections to two inconsistent labels |
| results/ | Committed before/after outputs and metrics |
| baseline.py | Original supplied baseline, preserved |

## Evaluation contract

The harness reports per-field lead precision/recall, retrieval document recall/precision and top-1 relevance, extractive grounded-answer rate, correct-refusal rate, reply-script match, mean/p95 latency, provider calls, tokens, per-step usage, estimated API cost, and sliced breakdowns by `lang_mode` (`en`, `ne_deva`, `ne_latin`, `mixed`) and key evaluation tags (`negative-fact`, `long-table`, `kb-gap`, `prompt-injection`, `ambiguous-number`, `echo-trap`, `phone-in-words`, `devanagari-digits`).

Groundedness is a deterministic audit: the selected source paragraphs must occur verbatim in the selected KB file, the reply body must equal the cleaned selected paragraphs, and the selected source must be among the annotated expected documents. It is not an LLM judge or a semantic entailment score. Script match checks Unicode script, not translation quality.

See NOTES.md before interpreting the scores. Baseline token counts are mock-mode prompt-length estimates, not measured live API usage; baseline step-level attribution is unavailable in the supplied instrumentation.
