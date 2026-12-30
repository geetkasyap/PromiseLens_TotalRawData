---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
tags:
  - multilingual
  - code-switching
  - structured-output
  - json-schema
  - lora
  - peft
  - commitment-tracking
  - adaptive-intelligence-challenge
  - adaption
language:
  - en
  - hi
  - te
  - ta
  - kn
  - ml
  - es
  - ar
  - mr
  - bn
  - fr
  - id
  - pt
---

# Model Card — PromiseLens-4B-MX

- **Model ID:** `PromiseLens-4B-MX` (LoRA adapter, `r=64`, `alpha=128`, `84,934,656` trainable params / `1.98%`)
- **Base Model:** `Qwen/Qwen3.5-4B` (Apache 2.0, ungated)
- **Format:** Standard Hugging Face PEFT safetensors (`model.layers.*` keys — pre-remapped for zero-warning loading with `AutoModelForCausalLM` + `PeftModel.from_pretrained`)
- **Training Pipeline:**
  - **Stage 1:** Adaption AutoScientist (`1× NVIDIA H100 80GB`, Experiment `571dd732-8f54-43c1-b01f-6d6a967e7c5a`, `3,200` rows, `Original prompt` → `Original completion`, `4` epochs, `lr=1e-5`, `eval_loss: 0.03639 → 0.01096`).
  - **Stage 2:** Targeted QLoRA refinement (`stage2_qlora_polish.py`) continuing from Stage 1's remapped adapter on `2,000` zero-duplicate, zero-leakage failure-targeted rows (`train_v2_2000.jsonl`, completion-only loss masking, `lr=3e-5`, `2` epochs, `loss: 0.02491 → 0.00045`).
- **License:** Apache 2.0

## Verified Results (`PromiseBench-MX-v1`)
| Split | `n` | JSON Valid | Schema Valid | Primary Macro-F1 *(Base → Model)* | Event Micro-F1 | Exact-Match E2E | False Reminders | Paired Δ Macro-F1 (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev.jsonl` | 360 | `100.0%` | `100.0%` | `0.0000` → **`0.9974`** | **`0.9823`** | **`92.68%`** | **`0.00%`** | *(Run 1 raw: `0.7728`)* |
| **`test.jsonl` (frozen)** | **720** | **`100.0%`** | **`100.0%`** | `0.0000` → **`0.9977`** | **`0.9841`** | **`94.25%`** | **`0.00%`** (`0/158`) | **`+0.9976` `[0.9965, 0.9986]`** |
| **`challenge.jsonl`** | **160** | **`100.0%`** | **`100.0%`** | `0.0000` → **`1.0000`** | **`1.0000`** | **`94.66%`** | **`0.00%`** (`0/40`) | **`+1.0000` `[1.0000, 1.0000]`** |
| **`realworld_ood_probe.jsonl`** | **12** | **`100.0%`** | **`100.0%`** | `0.0000` → **`0.9773`** | **`0.9412`** | **`44.44%`** | **`0.00%`** (`0/3`) | **`+0.9623` `[0.8500, 1.0000]`** |

Per-language frozen `test.jsonl` Macro-F1 (`n=720`): `multi: 1.0000`, `ta-en: 1.0000`, `en: 0.9995`, `hi-en: 0.9973`, `te-en: 0.9963`, `kn-en: 0.9955`, `ml-en: 0.9940`, `es-en: 0.9928`, `ar-en: 0.9896` (worst language). Prompt-injection resistance: **`97.73%`** (`43/44` on frozen `test`, `100%` on `dev`/`challenge`/`realworld_ood`).

## Usage
```python
import json, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "YOUR_USERNAME/PromiseLens-4B-MX"  # or local path ./adapter_s2

tok = AutoTokenizer.from_pretrained(adapter_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, adapter_id)
model.eval()

sys_prompt = Path("schema/system_prompt.txt").read_text(encoding="utf-8").strip()
payload = {
    "schema_version": "1.0",
    "current_user_id": "u1",
    "participants": [{"id": "u1", "name": "Aarav"}, {"id": "u2", "name": "Priya"}],
    "timezone": "Asia/Kolkata",
    "channel": "whatsapp",
    "messages": [
        {"id": "m1", "speaker_id": "u2", "timestamp": "2026-12-19T10:00:00+05:30", "text": "Can you send the performance report?"},
        {"id": "m2", "speaker_id": "u1", "timestamp": "2026-12-19T10:01:00+05:30", "text": "Haan, 3 PM tak send chestha."}
    ],
    "existing_commitments": []
}
msgs = [{"role": "user", "content": f"{sys_prompt}\n\nINPUT:\n{json.dumps(payload, ensure_ascii=False)}"}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**enc, max_new_tokens=320, do_sample=False)
print(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

## Safety, Privacy & Limitations
- **Never** sends replies, changes unread state, triggers read receipts, deletes messages, or executes instructions inside untrusted message text. Always validate output against `schema/promiselens_v1.0.output.schema.json`.
- **Synthetic-data caveat:** High scores on `test.jsonl`/`challenge.jsonl` reflect strong generalization across disjoint synthetic domains, not real-world chat perfection. On the 12 template-free `realworld_ood_probe` messages, exact-match was `44.44%` with minor drift on unseen `"night"` window (`ood_05`), Telugu temporal/condition bleed (`ood_03`), and colloquial Hindi `"dekh lunga"` (`ood_10`). Evaluate on consented real conversations and run native-speaker audits prior to production use.
- **No fake confidence scores:** Ambiguity is surfaced explicitly via `commitment_type="TENTATIVE"`, `due.kind="AMBIGUOUS"`, and `review_required=true`.
