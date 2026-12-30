"""Fast batched inference runner for PromiseBench-MX on Google Colab T4 GPU (or local RTX 3050).

Supports:
- Base Hugging Face models (exact checkpoint ID + optional revision)
- LoRA adapters exported by Adaption AutoScientist (PEFT format: adapter_config.json + adapter_model.safetensors)
- Optional 4-bit quantization (for 4B/7B models on tight VRAM)
- Identical system prompt & greedy deterministic decoding across baseline and fine-tuned models.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_prompt(tokenizer, system_prompt: str, input_obj: dict, embed_system_in_user: bool = False) -> str:
    payload = json.dumps(input_obj, ensure_ascii=False)
    if embed_system_in_user:
        messages = [{"role": "user", "content": f"{system_prompt}\n\nINPUT:\n{payload}"}]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": payload},
        ]
    # Disable Qwen3/3.5 thinking mode if supported so outputs are strict raw JSON
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="Exact HF base model ID")
    parser.add_argument("--adapter-dir", default=None, help="Optional PEFT LoRA adapter directory")
    parser.add_argument("--revision", default=None, help="Optional HF commit revision")
    parser.add_argument("--system-prompt", type=Path, required=True)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--embed-system-in-user", action="store_true", help="Put system_prompt inside user message to match single-turn SFT prompt/completion pairs")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    system_prompt = args.system_prompt.read_text(encoding="utf-8").strip()
    rows = load_jsonl(args.input_jsonl)
    if args.limit > 0:
        rows = rows[: args.limit]

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tok_src = args.adapter_dir if args.adapter_dir and (Path(args.adapter_dir) / "tokenizer.json").exists() else args.model_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src, revision=args.revision if tok_src == args.model_id else None, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"device_map": "auto", "trust_remote_code": True}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    print(f"Loading base model: {args.model_id} (revision={args.revision}, 4bit={args.load_in_4bit})...")
    model = AutoModelForCausalLM.from_pretrained(args.model_id, revision=args.revision, **load_kwargs)
    if args.adapter_dir:
        from peft import PeftModel
        print(f"Loading LoRA adapter from: {args.adapter_dir}")
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_done = 0

    with args.output_jsonl.open("w", encoding="utf-8") as fout:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            prompts = [build_prompt(tokenizer, system_prompt, r["input"], args.embed_system_in_user) for r in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for row, seq in zip(batch, gen):
                out_text = tokenizer.decode(seq[in_len:], skip_special_tokens=True).strip()
                fout.write(json.dumps({"id": row["id"], "raw_prediction": out_text}, ensure_ascii=False) + "\n")
            n_done += len(batch)
            elapsed = time.time() - t0
            print(f"[{n_done}/{len(rows)}] elapsed={elapsed:.1f}s ({n_done/max(elapsed,1e-6):.2f} rows/s)", flush=True)

    total = time.time() - t0
    print(f"DONE: {n_done} rows in {total:.1f}s -> {args.output_jsonl}")


if __name__ == "__main__":
    main()
