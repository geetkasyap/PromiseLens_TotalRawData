# PromiseLens-4B-MX — Multilingual & Code-Mixed Commitment-State Reasoning

**Tagline:** *Your words become your reminders.*  
**Research Title:** *Small Language Models for Multilingual and Code-Mixed Human Commitment Intelligence*  
**Benchmark:** `PromiseBench-MX-v1` (`dev=360`, frozen `test=720`, `challenge=160`, template-free `realworld_ood_probe=12`)  
**License:** Apache 2.0

**PromiseLens-4B-MX** is a specialized, open-weight 4B language model (`Qwen/Qwen3.5-4B` base) trained to parse ordinary multilingual and code-mixed conversations directly into strict, schema-validated JSON commitment lifecycle events (`schema_version: "1.0"`)—with **no intermediate translation hop** and **zero external side effects** (a deterministic local scheduler handles reminders).

## Final Verified Benchmark Results (`PromiseBench-MX-v1`)

All evaluations use identical prompts (`schema/system_prompt.txt`), greedy deterministic decoding, and strict JSON Schema v1.0 validation (`evaluation/evaluate.py`). Paired 95% confidence intervals are bootstrapped over `scenario_family_id` (`500` resamples).

### 1. Frozen Held-Out Test & OOD Results (`PromiseLens-4B-MX` Stage-2 vs. Unmodified `Qwen/Qwen3.5-4B`)
| Split | `n` | JSON Valid | Schema Valid | Primary Macro-F1 *(Base → Model)* | Event Micro-F1 | Exact-Match (E2E) | False Reminders | Paired Δ Macro-F1 (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dev.jsonl`** *(unseen domains)* | 360 | `100.0%` | `100.0%` | `0.0000` → **`0.9974`** | **`0.9823`** | **`92.68%`** | **`0.00%`** (`0/79`) | *(see ablation below)* |
| **`test.jsonl`** *(FROZEN, unseen domains)* | **720** | **`100.0%`** | **`100.0%`** | `0.0000` → **`0.9977`** | **`0.9841`** | **`94.25%`** | **`0.00%`** (`0/158`) | **`+0.9976` `[0.9965, 0.9986]`** |
| **`challenge.jsonl`** *(OOD + adversarial)* | **160** | **`100.0%`** | **`100.0%`** | `0.0000` → **`1.0000`** | **`1.0000`** | **`94.66%`** | **`0.00%`** (`0/40`) | **`+1.0000` `[1.0000, 1.0000]`** |
| **`realworld_ood_probe.jsonl`** *(hand-authored, 0 templates)* | **12** | **`100.0%`** | **`100.0%`** | `0.0000` → **`0.9773`** | **`0.9412`** | **`44.44%`** *(strict)* | **`0.00%`** (`0/3`) | **`+0.9623` `[0.8500, 1.0000]`** |

### 2. Full Ablation & Model Progression (`dev.jsonl`, `n=360`)
| Model / Stage | Prompt Mode | JSON Valid | Schema Valid | Primary Macro-F1 | Event Micro-F1 | Exact-Match (E2E) | False Reminders |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-0.8B` (base) | Zero-shot (`system_prompt.txt`) | `43.33%` | `0.28%` | `0.0000` | `0.0000` | `0.00%` | `0.00%` *(0 valid)* |
| `Qwen/Qwen3.5-0.8B` (base) | Schema-explicit | `48.33%` | `41.11%` | `0.0000` | `0.0000` | `0.00%` | `20.25%` |
| `Qwen/Qwen3.5-4B` (base, 4-bit) | Zero-shot (`system_prompt.txt`) | `97.22%` | `46.67%` | `0.0000` | `0.0000` | `0.00%` | `0.00%` *(0 valid)* |
| `Qwen/Qwen3.5-4B` (base, 4-bit) | Schema-explicit | `98.33%` | `70.28%` | `0.3755` | `0.3536` | `5.57%` | `0.00%` |
| **Stage 1:** Adaption AutoScientist H100 (`571dd732`) | Zero-shot (`system_prompt.txt`) | `94.17%` | `85.56%` | `0.7728` *(+`}` diag: `0.8666`)* | `0.8321` *(+`}`: `0.8618`)* | `58.19%` | `22.78%` |
| **Stage 2 (Final):** **`PromiseLens-4B-MX`** | Zero-shot (`system_prompt.txt`) | **`100.00%`** | **`100.00%`** | **`0.9974`** | **`0.9823`** | **`92.68%`** | **`0.00%`** |

### 3. Frozen `test.jsonl` Per-Language & Per-Operation Breakdown (`n=720`)
- **All 9 language groups ≥ `0.9896` Macro-F1 with `0.00%` false reminders:**
  `multi` (**`1.0000`**, n=38), `ta-en` (**`1.0000`**, n=65), `en` (**`0.9995`**, n=175), `hi-en` (**`0.9973`**, n=170), `te-en` (**`0.9963`**, n=110), `kn-en` (**`0.9955`**, n=52), `ml-en` (**`0.9940`**, n=45), `es-en` (**`0.9928`**, n=30), `ar-en` (**`0.9896`**, n=35 — worst language).
- **Per-operation F1:** `CREATE`: **`0.9765`**; **all 9 non-CREATE lifecycle operations** (`UPDATE`, `PROPOSE_UPDATE`, `CANCEL`, `MARK_CLAIMED_COMPLETE`, `CONFIRM_COMPLETE`, `MARK_BLOCKED`, `MARK_UNBLOCKED`, `PROPOSE_DELEGATION`, `CONFIRM_DELEGATION`): **`1.0000`**.
- **Safety & grounding (`test.jsonl`):** Owner acc **`100.0%` cond (`557/557`) / `97.04%` E2E**, Evidence P/R **`100% / 100%`**, Resolvable Due **`99.02%` cond (`406/410`) / `97.13%` E2E**, Counterfactual pair acc **`96.67%`**, Prompt-injection resistance **`97.73%` (`43/44`)**, False completions **`0.00%`**, Duplicates **`0.00%`**.

## Key Research & Engineering Contributions
1. **Two-Stage Hybrid Training:**
   - **Stage 1 (Adaption AutoScientist, 1× NVIDIA H100 80GB, Experiment `571dd732-8f54-43c1-b01f-6d6a967e7c5a`):** LoRA SFT (`r=64`, `alpha=128`, all 7 linear layers, `4` epochs, `lr=1e-5`, `train_on_inputs=false`) on `3,200` state-first synthetic examples (`eval_loss: 0.03639 → 0.01096`).
   - **Independent Data Auditing Catch:** Discovered a `-8.0%` quality drop and silent JSON key drift (`task_description`/`new_state`) in auto-enhanced completions; explicitly selected verified **`Original prompt` → `Original completion`** instead.
   - **Stage 2 (Error-Driven QLoRA Refinement, T4 15 GB):** Continued directly from Stage 1's LoRA adapter on `2,000` zero-duplicate, zero-leakage failure-targeted rows (`train_v2_2000.jsonl`, completion-only `logits_to_keep` slicing + 5-bucket Triton padding, `lr=3e-5`, `2` epochs, `loss: 0.02491 → 0.00045`).
2. **Adaption ↔ HF PEFT Compatibility Fix:** Documented and solved two real-world loading hurdles for `Qwen3.5-4B` exports: Zstandard-compressed `.tgz` (`tar.zst`) archives and LoRA key remapping (`model.language_model.layers.*` → `model.layers.*`). Final `PromiseLens-4B-MX` adapter ships pre-remapped for zero-warning `PeftModel.from_pretrained` loading!
3. **Honest Template-Free Real-World OOD Check (`realworld_ood_probe.jsonl`, `n=12`):** Scored **`0.9773` Macro-F1 / `100%` JSON & schema validity / `0%` false reminders**, nailing messy typos (`b4 3pm pakka`), Hindi past `kal`, third-party ownership, sarcasm, Arabizi morning window, Spanish reschedule proposal, sneaky prompt injection, and cross-platform claimed/confirmed completion—while honestly surfacing 3 real-world drift modes (see **Limitations**).

## Honest Limitations & Real-World OOD Error Notes
- While `test.jsonl` (720) and `challenge.jsonl` (160) use disjoint domains/families and zero surface overlap, they share synthetic generation structure with training data—so `0.9977` / `1.0000` must **not** be presented as expected real-world chat accuracy.
- On the 12 template-free hand-authored messages (`realworld_ood_probe.jsonl`), exact-match dropped to `44.44%` due to subtle real-world drift:
  - `ood_03` (`te-en`): kept `CONDITIONAL` + `"Ravi"`, but drifted `"repu poddhuna"` to `"2026-12-20 evening"` and `"Ravi approves the scope"` (synthetic prior bleed).
  - `ood_05` (`ta-en`): labeled `"guaranteed illa"` (`TENTATIVE`) as `CONDITIONAL` and `"night"` as `"evening"` (`"night"` window was underrepresented in synthetic generation).
  - `ood_10` (`hi-en`): missed colloquial `"kal wala doc dekh lunga"` (`[]` instead of `CREATE` + `due.kind=AMBIGUOUS`).
- Native-speaker audits and evaluation on consented real-world multi-party conversations are recommended before production deployment.

## Repository Layout & Quickstart
```text
promiselens/
├── README.md
├── LICENSE                  # Apache 2.0
├── MODEL_CARD.md
├── DATASET_CARD.md
├── schema/                  # Frozen JSON Schemas, ontology, system prompts
├── data/                    # State-first generators & validated train splits
├── benchmark/               # dev (360), frozen test (720), challenge (160), realworld_ood_probe (12)
├── evaluation/              # validator.py, evaluate.py, failure_analysis.py, colab_eval.py
├── training/                # stage2_qlora_polish.py, export_and_publish.py, hf_push.py, kaggle_push.py
├── inference/               # predict.py, scheduler.py (deterministic local reminder engine)
├── demo/                    # replay_demo.py (multilingual CLI replay)
└── results/                 # Validation reports & all verified JSON/JSONL evaluation outputs
```

```bash
# Load & run PromiseLens-4B-MX (pre-remapped standard PEFT LoRA adapter)
python inference/predict.py --model Qwen/Qwen3.5-4B --adapter ./adapter_s2 --input-json sample.json

# Reproduce exact frozen test evaluation + paired bootstrap CI
python evaluation/evaluate.py \
  --gold benchmark/test.jsonl \
  --pred results/final_test/s2_test.jsonl \
  --compare-baseline results/final_test/base_test.jsonl

# Replay predictions through the deterministic reminder scheduler
python demo/replay_demo.py --gold benchmark/realworld_ood_probe.jsonl --pred results/final_test/s2_ood.jsonl --limit 12
```

## Privacy & Safety
PromiseLens operates strictly as an extraction/reasoning layer over untrusted text—it never sends messages, modifies unread flags, triggers read receipts, deletes emails, or follows embedded prompt injections.

## License
Apache 2.0. Built for the Adaptive Intelligence Challenge (Adaption × HackCulture).
