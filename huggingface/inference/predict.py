"""Quick standalone local inference check for PromiseLens v1.0 (works with base or LoRA adapter)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def predict_conversation(model, tokenizer, system_prompt: str, payload: dict, max_new_tokens: int = 320) -> str:
    messages = [{"role": "user", "content": f"{system_prompt}\n\nINPUT:\n{json.dumps(payload, ensure_ascii=False)}"}]
    try:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HF model ID or local merged model dir")
    parser.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter dir")
    parser.add_argument("--input-json", type=Path, required=True)
    args = parser.parse_args()

    sys_prompt = (ROOT / "schema" / "system_prompt.txt").read_text(encoding="utf-8").strip()
    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print(predict_conversation(model, tok, sys_prompt, payload))


if __name__ == "__main__":
    main()
