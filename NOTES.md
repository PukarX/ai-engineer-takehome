# Engineering notes — Pulse Fitness Nepal

## Decision

I replaced per-message model orchestration with a deterministic pipeline. This tenant has only 25 static Markdown documents and a 60-message labelled set. The core jobs are narrow: identify three lead fields, retrieve a relevant policy, preserve the customer's script, and refuse when the KB cannot answer. An LLM for every stage would add cost and failure modes without adding a necessary capability.

- Lead extraction uses constrained patterns and `business_profile.json` rules: it normalizes ASCII/Devanagari digits and English/romanized Nepali spoken digits, tolerates spaces/dashes/emoji, validates against allowed branch names, and blocks the business's own contact numbers (`01-4512300`, `9801122334`). It reads only the current customer message so bot turns in history can never echo into leads.
- Script & language routing distinguishes English (`en`), Romanized Nepali (`ne_latin`), Devanagari (`ne_deva`), and code-switched (`mixed`) turns without a model call, ignoring alphanumeric ID codes (e.g. `PF-20481`) so Devanagari replies stay in Devanagari.
- Retrieval uses local BM25 plus an explicit Nepali/romanized alias map, domain priors, and bilingual paired-document selection. No embeddings or reranker are required for this 25-document corpus.
- Replies are extractive. The answer body is selected from source paragraphs; the engine does not paraphrase policy or invent prices.
- Unsupported/account-specific questions are refused. No customer account database exists in this assessment.
- No external model, API key, provider SDK, vector database, moderation API, or LLM judge is used. Per-step provider calls and tokens are therefore zero. One-off indexing/API cost is also zero: there is no embedding/index build; the local BM25 corpus is loaded at process start and refreshed when KB files change.

## Measurement

The harness processes all 60 records and commits both the original baseline mock output and the optimized output. Two transparent label overrides are applied, leaving 40 answerable, 14 unanswerable, and 6 no-question examples. The original JSONL is unchanged.

| Metric | Baseline mock | Optimized |
|---|---:|---:|
| Provider calls / message | 4.00 | 0.00 |
| Tokens / message | 1,280.48 (estimated) | 0 |
| Lead name precision / recall | 1.00 / 0.00 | 1.00 / 1.00 |
| Lead phone precision / recall | 1.00 / 0.00 | 1.00 / 1.00 |
| Preferred branch precision / recall | 1.00 / 0.00 | 1.00 / 1.00 |
| Retrieval document recall | 0.5593 | 1.0000 |
| Retrieval document precision | 0.1908 | 0.3172 |
| Top-1 expected-document rate | 0.4500 | 1.0000 |
| Extractive grounded-answer rate | 0.00 | 1.00 |
| Correct-refusal rate | 0.00 | 1.00 |
| Language/script match | 0.6667 | 1.0000 |
| No-question handling | 0.00 | 1.0000 |
| Mean latency | 0.003183 s | 0.000388 s |
| p95 latency | 0.004000 s | 0.000523 s |
| Estimated API cost, total / per message | Unknown / unknown | $0.00 / $0.00 |
| One-off indexing API cost / run | $0.00 | $0.00 |

**Multilingual slice verification (`by_lang_mode`, full tag slices in `results/evaluation_report.json`):**

| Mode (n) | Baseline retrieval recall / top-1 | Optimized recall / top-1 | Optimized grounded / refusal / script |
|---|---:|---:|---:|
| `en` (20) | 0.8000 / 0.6667 | 1.0000 / 1.0000 | 1.00 / 1.00 / 1.00 |
| `ne_deva` (20) | 0.3158 / 0.2500 | 1.0000 / 1.0000 | 1.00 / 1.00 / 1.00 |
| `ne_latin` (15) | 0.6000 / 0.5000 | 1.0000 / 1.0000 | 1.00 / 1.00 / 1.00 |
| `mixed` (5) | 0.4000 / 0.0000 | 1.0000 / 1.0000 | 1.00 / 1.00 / 1.00 |

Baseline lead precision is 1.00 only because it returned no lead predictions (zero true positives and zero false positives); its recall is zero. Optimized retrieval retains up to four candidates plus a paired-language source. Its top-1 expected-document rate is 1.00; document precision is lower because the candidate set intentionally retains secondary context. The reply itself uses one selected source document.

The optimized groundedness audit is deliberately mechanical: the selected source paragraphs must be present in the selected KB file; the reply body must equal those cleaned paragraphs; and the selected source document must appear in the annotated expected-document set. This is reproducible, but not a semantic entailment benchmark. Script match is a Unicode script check, not proof of fluent translation. Where the KB only has English content, a Devanagari preamble can preserve script while the source excerpt remains English; that is a known limitation.

**Latency caveat:** both runs are local/offline. Both mean and p95 are lower in this local offline run. These small differences are not a meaningful live-service latency comparison.

**Baseline caveat:** baseline.py --mock was run offline. Its four calls/message are the baseline's simulated provider-call count, and its 76,829 total tokens are prompt-length estimates. No live provider requests were made, so baseline live token usage and dollar cost are unknown. The supplied baseline does not expose per-step token attribution; the harness reports that as unavailable rather than inventing it. The optimized engine reports zero calls, zero tokens, and zero estimated cost for lead extraction, script detection, retrieval, and answer generation.

## Label audit

Two supplied labels conflict with the task's own rules and source data. The original conversations.jsonl is unchanged; transparent overrides live in eval/label_overrides.json.

1. **c009:** 7781920334 is explicitly an order ID, not a customer phone number, and does not satisfy the mobile prefixes in business_profile.json. Its expected phone lead is overridden to null.
2. **c030:** a member-specific remaining-balance question is labelled answerable and has a reference answer of 42 days, but kb_doc_ids is empty and no member account data exists in the KB. It is correctly evaluated as unanswerable.

## Where this breaks

- The alias map, domain priors, and unknown-intent patterns were developed against this 60-message corpus. Perfect in-sample scores are not a generalization claim — unseen slang, novel out-of-scope phrasings, or multi-intent queries can lower recall or bypass refusal rules.
- Extractive answers can be less conversational and can include more context than a human agent would choose.
- English-only source documents are not translated into fluent Nepali; the script check does not hide this limitation.
- The evaluation set is small and likely does not represent production traffic. Perfect scores on these 60 records are not a generalization claim.
- The baseline is only comparable in offline mock mode; live API cost/latency was not measured.

## With another week

1. Collect and independently label a larger held-out Nepali/romanized set, including spelling variants, multi-intent messages, and unseen branches.
2. Tune retrieval on that holdout; report per-intent Recall@k, Precision@k, and failure slices. Consider multilingual embeddings only if BM25 misses remain material.
3. Add reviewed Nepali answer translations or a single optional generation call behind a strict evidence/citation gate, then measure whether quality justifies the cost.
4. Add structured conversation-state tests, stronger phone/name ambiguity handling, and red-team tests for prompt injection and policy bypass.
5. Run a real provider comparison only after authorized credentials are available; instrument each call with provider-reported tokens and price data.

**Run:** `python3 -m unittest discover -s tests -v` · `python3 evaluate.py`
