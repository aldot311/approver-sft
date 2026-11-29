"""LoRA SFT of Qwen3-4B-Base on our 158 approver rows only (no outside data).

Usage:
  uv run --with torch --with transformers --with peft --with accelerate python train.py \
      --base /path/to/qwen3-4b-base --tokenizer /path/to/adapter-export --out /path/to/our-adapter

Settings were fixed before looking at test results and match the Adaption run where possible
(LoRA r16, alpha 32, all attention + MLP projections, 3 epochs, cosine schedule, loss on the
completion only). Learning rate is 2e-4 instead of 5e-5 because 158 rows give far fewer steps.
"""
import argparse
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    examples = []
    for line in open(a.train):
        r = json.loads(line)
        prompt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        # end on <|endoftext|>: the base model never trained <|im_end|>, and LoRA leaves embeddings frozen,
        # so a model taught to end on <|im_end|> emits a glitch token instead of stopping
        c_ids = tok(r["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        examples.append((p_ids + c_ids, [-100] * len(p_ids) + c_ids))

    steps = math.ceil(len(examples) / a.accum) * a.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    model.train()
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        random.shuffle(examples)
        for i in range(0, len(examples), a.accum):
            batch = examples[i:i + a.accum]
            total = 0.0
            for ids, labels in batch:
                out = model(input_ids=torch.tensor([ids], device=device),
                            labels=torch.tensor([labels], device=device))
                (out.loss / len(batch)).backward()
                total += out.loss.item() / len(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            print(f"epoch {ep+1} step {step}/{steps} loss {total:.4f} {time.time()-t0:.0f}s", flush=True)

    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
