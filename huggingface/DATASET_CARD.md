# Dataset Card — PromiseLens v1.0 & PromiseBench-MX

## Summary
**PromiseLens** is a synthetic, state-first multilingual and code-mixed commitment-state reasoning dataset and independent benchmark (**PromiseBench-MX**). Instead of collecting private emails or chats, every scenario constructs the ground-truth structured commitment state first (participant IDs, timestamps, timezones, operations, lifecycle transitions, temporal constraints, conditions, and review flags) and deterministically renders natural conversational realizations across **9 language groups** and **8 script systems**.

## Splits & Verified Validation Stats
Generated via [generate_dataset.py](data/generate_dataset.py) and audited with [validator.py](evaluation/validator.py):

| Split | Rows | Unique Scenario Families | Positive / Negative | Exact Dupes | Schema Errors | Cross-Split Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` (`data/train.jsonl`) | 3,200 | 2,936 | 2,494 / 706 | 45 *(deduped in Adaptive Data)* | **0** | **None** |
| `pilot_150` (`data/pilot_150.jsonl`) | 150 | stratified slice | — | — | **0** | *(subset of train)* |
| `dev` (`benchmark/dev.jsonl`) | 360 | 333 | 281 / 79 | 0 | **0** | **None** |
| `test` (`benchmark/test.jsonl`, **FROZEN**) | 720 | 660 | 562 / 158 | 0 | **0** | **None** |
| `challenge` (`benchmark/challenge.jsonl`) | 160 | 146 | 120 / 40 | 0 | **0** | **None** |

- **Strict domain isolation:** Task domains in `train`, `dev`, `test`, and `challenge` are disjoint (e.g., `train` covers sprint/report/invoice tasks; `test` covers unseen lab calibration, customs clearance, clinic rosters, lease renewals, compliance audits, and vendor SLAs).
- **Zero contamination guarantee:** Only `train` (`data/adaption_train_with_sys.jsonl`) is ever uploaded to Adaption Adaptive Data or AutoScientist. `dev`, `test`, and `challenge` never enter training, augmentation, or adaptation.

## Languages & Scripts Covered
- English (`en`, ~25%) — Latin
- Hindi/Hinglish (`hi-en`, ~20%) — Latin + Devanagari (includes Hindi `kal` past vs. future disambiguation pairs)
- Telugu/Teluglish (`te-en`, ~15%) — Latin + Telugu
- Tamil/Tanglish (`ta-en`, ~10%) — Latin + Tamil
- Kannada/Kanglish (`kn-en`, ~8%) — Latin + Kannada
- Malayalam/Manglish (`ml-en`, ~7%) — Latin + Malayalam
- Spanish/Spanglish (`es-en`, ~5%) — Latin
- Arabic/Arabizi (`ar-en`, ~5%) — Latin + Arabic
- Additional multilingual (`multi`: Marathi, Bengali, French, Indonesian, Portuguese, ~5%) — Mixed

## Scenario Categories & Operations
All **10 lifecycle operations** appear in `train`, `dev`, and `test`:
`CREATE`, `UPDATE`, `PROPOSE_UPDATE`, `CANCEL`, `MARK_CLAIMED_COMPLETE`, `CONFIRM_COMPLETE`, `MARK_BLOCKED`, `MARK_UNBLOCKED`, `PROPOSE_DELEGATION`, `CONFIRM_DELEGATION`.

Categories: explicit/implicit creation, hard negatives (refusals, unaccepted requests, questions, suggestions, wishes, sarcasm, historical statements, quoted old commitments), temporal reasoning & ambiguity (cross-midnight, month boundaries, `TIME_WINDOW` without invented clock times, `scheduling_policy` resolution, relative events, ambiguous deadlines), conditional/tentative commitments with minimal counterfactual pairs (`pair_id`), lifecycle state transitions, multi-owner/cross-platform reconciliation (including ambiguous merges), and adversarial prompt injections.

## Privacy & Safety
- **100% synthetic data.** No private Teams messages, personal emails, employer records, or PII were collected or uploaded.
- Adversarial prompt-injection payloads appear inside message `text` and `quoted_text` so models learn to treat message content strictly as untrusted data.

## Limitations
- Synthetic templates—even with disjoint domains, randomized timestamps/timezones, fillers, and stylistic variation—are cleaner and more predictable than real-world noisy multi-party chat threads.
- Native-speaker human audits of regional transliteration nuance (especially rarer languages `ml-en`, `ar-en`, `es-en`, `multi`) are recommended before production claims.
- Do not claim production performance on any language without separately evaluating real consented user conversations.

## License
Apache 2.0.
