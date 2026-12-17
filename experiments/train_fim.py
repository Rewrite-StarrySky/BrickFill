"""BrickFill V1: continue-train a BrickGPT LoRA on the fill-in-the-middle + original examples from build_fim_dataset.py.

Usage (gen env): python -I train_fim.py --out out/v1/run1 [--train out/fim/train.jsonl] [--eval out/fim/eval.jsonl]
                 [--init adapter|base] [--lr 2e-4] [--epochs 1] [--max_samples N] [--max_steps N] [--eval_samples 200]
The loss is on the assistant answer only (the prompt is given at inference). LoRA r=32 / alpha=16 on q,v as in the released
adapter; bf16 autocast, base weights in bf16, LoRA weights in fp32. Recipe otherwise follows scripts/finetune.zsh of BrickGPT
(cosine schedule, 100 warm-up steps, effective batch 8, max length 8192).
"""
import argparse
import json
import os
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

ADAPTER = 'AvaLovelace/BrickGPT'
BASE = 'meta-llama/Llama-3.2-1B-Instruct'


def encode(tokenizer, messages, max_length):
    """Token ids of the whole chat and labels that keep only the assistant answer (and its end-of-turn token)."""
    prompt = tokenizer.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True)
    if full[:len(prompt)] != prompt or len(full) > max_length:
        return None
    return {'input_ids': full, 'labels': [-100] * len(prompt) + full[len(prompt):]}


def load_split(path, tokenizer, max_length, limit=None, want_fim=None):
    rows, dropped = [], 0
    with open(path) as f:
        for line in f:
            messages = json.loads(line)['messages']
            if want_fim is not None and ('### Region to fill' in messages[1]['content']) != want_fim:
                continue
            ex = encode(tokenizer, messages, max_length)
            if ex is None:
                dropped += 1
                continue
            rows.append(ex)
            if limit and len(rows) >= limit:
                break
    return rows, dropped


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b['input_ids']) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b['input_ids'])
            ids[i, :k], labels[i, :k], mask[i, :k] = (torch.tensor(b['input_ids']), torch.tensor(b['labels']), 1)
        return {'input_ids': ids, 'labels': labels, 'attention_mask': mask}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--train', default='out/fim/train.jsonl')
    p.add_argument('--eval', default='out/fim/eval.jsonl')
    p.add_argument('--init', choices=['adapter', 'base'], default='adapter')
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--epochs', type=float, default=1.0)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--accum', type=int, default=8)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--max_length', type=int, default=8192)
    p.add_argument('--max_samples', type=int, default=None)
    p.add_argument('--max_steps', type=int, default=-1)
    p.add_argument('--eval_samples', type=int, default=200)
    p.add_argument('--eval_steps', type=int, default=250)
    p.add_argument('--save_steps', type=int, default=250)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--grad_ckpt', action='store_true')
    p.add_argument('--resume', action='store_true', help='continue from the newest checkpoint in --out')
    p.add_argument('--adapter', default=ADAPTER, help='LoRA to start from (--init adapter) or to evaluate')
    p.add_argument('--eval_only', action='store_true', help='skip training: print eval losses of --adapter (use with --max_samples 8)')
    a = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    t0 = time.perf_counter()
    train, dropped = load_split(a.train, tokenizer, a.max_length, a.max_samples)
    ev_fim, _ = load_split(a.eval, tokenizer, a.max_length, a.eval_samples, want_fim=True)
    ev_orig, _ = load_split(a.eval, tokenizer, a.max_length, a.eval_samples, want_fim=False)
    n_tok = sum(len(r['input_ids']) for r in train)
    n_ans = sum(sum(1 for t in r['labels'] if t != -100) for r in train)
    print(f'data: {len(train)} train examples ({dropped} dropped), {n_tok / len(train):.0f} tokens each on average, '
          f'{100 * n_ans / n_tok:.0f}% of them supervised; eval: {len(ev_fim)} fill + {len(ev_orig)} original; '
          f'tokenized in {time.perf_counter() - t0:.0f}s', flush=True)

    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    if a.init == 'adapter':
        model = PeftModel.from_pretrained(base, a.adapter, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=32, lora_alpha=16, lora_dropout=0.05, target_modules=['q_proj', 'v_proj'],
                                                task_type='CAUSAL_LM'))
    if a.grad_ckpt:
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    print('trainable dtypes:', {str(p_.dtype) for p_ in model.parameters() if p_.requires_grad}, flush=True)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'run_config.json'), 'w') as f:
        json.dump({**vars(a), 'n_train': len(train), 'mean_tokens': n_tok / len(train), 'supervised_fraction': n_ans / n_tok}, f, indent=1)
    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum, learning_rate=a.lr, lr_scheduler_type='cosine', warmup_steps=a.warmup,
        num_train_epochs=a.epochs, max_steps=a.max_steps, bf16=True, logging_steps=10, eval_strategy='steps',
        eval_steps=a.eval_steps, save_strategy='steps', save_steps=a.save_steps, save_total_limit=3, report_to=[],
        dataloader_num_workers=2, remove_unused_columns=False, seed=a.seed, gradient_checkpointing=a.grad_ckpt)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset={'fill': ev_fim, 'orig': ev_orig},
                      data_collator=Collator(tokenizer.pad_token_id))
    if a.eval_only:
        print(json.dumps(trainer.evaluate(), indent=1), flush=True)
        return
    last = get_last_checkpoint(a.out) if a.resume else None
    print('resuming from', last, flush=True)
    result = trainer.train(resume_from_checkpoint=last)
    steps = result.global_step
    print(f'trained {steps} steps in {result.metrics["train_runtime"]:.0f}s; about '
          f'{steps * a.batch * a.accum * n_tok / len(train) / result.metrics["train_runtime"]:.0f} tokens/s; '
          f'peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
    trainer.save_model(os.path.join(a.out, 'final'))
    print(json.dumps(trainer.evaluate(), indent=1), flush=True)


if __name__ == '__main__':
    main()
