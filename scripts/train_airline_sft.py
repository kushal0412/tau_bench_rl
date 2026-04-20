#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def _split_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SFT fine-tuning for Tau2 airline traces with a HF Qwen model."
    )
    parser.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--eval-jsonl", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--save-merged-model",
        action="store_true",
        help="When using LoRA, also save a merged full checkpoint at <output-dir>/merged.",
    )
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    peft_config = None
    if args.use_lora:
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=_split_csv(args.lora_target_modules),
        )

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16
    torch_dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = load_dataset(
        "json",
        data_files=str(Path(args.train_jsonl)),
        split="train",
    )
    eval_dataset = None
    if args.eval_jsonl:
        eval_dataset = load_dataset(
            "json",
            data_files=str(Path(args.eval_jsonl)),
            split="train",
        )

    common_config = dict(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_seq_length,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=True,
        assistant_only_loss=True,
        model_init_kwargs={"torch_dtype": torch_dtype},
        report_to=[],
    )
    if eval_dataset is not None:
        common_config["eval_strategy"] = "steps"
        common_config["eval_steps"] = args.save_steps

    try:
        training_args = SFTConfig(**common_config)
    except TypeError:
        if "eval_strategy" in common_config:
            common_config["evaluation_strategy"] = common_config.pop("eval_strategy")
        training_args = SFTConfig(**common_config)

    trainer = SFTTrainer(
        model=args.model_name_or_path,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if args.use_lora and args.save_merged_model:
        from peft import AutoPeftModelForCausalLM

        merged_dir = Path(args.output_dir) / "merged"
        merged_model = AutoPeftModelForCausalLM.from_pretrained(
            args.output_dir,
            torch_dtype=torch_dtype,
        )
        merged_model = merged_model.merge_and_unload()
        merged_model.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)


if __name__ == "__main__":
    main()
