#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


def _split_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return json.dumps(completion, ensure_ascii=True, sort_keys=True)
    if isinstance(completion, list):
        return "\n".join(_completion_to_text(item) for item in completion)
    return str(completion)


def _tool_match_score(text: str, tool_names: Any) -> float:
    if tool_names is None:
        return 0.0
    if isinstance(tool_names, str):
        try:
            parsed = json.loads(tool_names)
            if isinstance(parsed, list):
                tool_names = parsed
            else:
                tool_names = [tool_names]
        except json.JSONDecodeError:
            tool_names = [tool_names]
    if not tool_names:
        return 0.0
    lowered = text.lower()
    matched = sum(1 for tool_name in tool_names if tool_name.lower() in lowered)
    return matched / len(tool_names)


def reward_against_reference(
    prompts: list[Any],
    completions: list[Any],
    reference_completion: list[str],
    expected_tool_names: list[Any] | None = None,
    **_: Any,
) -> list[float]:
    rewards: list[float] = []
    tool_names_list = expected_tool_names or [None] * len(completions)
    for completion, reference, tool_names in zip(
        completions, reference_completion, tool_names_list, strict=False
    ):
        completion_text = _completion_to_text(completion).strip()
        reference_text = (reference or "").strip()
        similarity = SequenceMatcher(None, completion_text, reference_text).ratio()
        tool_bonus = _tool_match_score(completion_text, tool_names)
        rewards.append(similarity + (0.5 * tool_bonus))
    return rewards


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run a prompt-level GRPO warm start on Tau2 airline traces. "
            "This is a cheaper proxy stage before full tau2 evaluation."
        )
    )
    parser.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-prompt-length", type=int, default=4096)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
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
    parser.add_argument("--use-vllm", action="store_true")
    parser.add_argument("--vllm-mode", default="server")
    parser.add_argument("--vllm-server-host", default=None)
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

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

    config_kwargs = dict(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_generations=args.num_generations,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=True,
        report_to=[],
        model_init_kwargs={"torch_dtype": torch_dtype},
    )
    if args.use_vllm:
        config_kwargs["use_vllm"] = True
        config_kwargs["vllm_mode"] = args.vllm_mode
        if args.vllm_server_host:
            config_kwargs["vllm_server_host"] = args.vllm_server_host

    training_args = GRPOConfig(**config_kwargs)
    trainer = GRPOTrainer(
        model=args.model_name_or_path,
        args=training_args,
        train_dataset=train_dataset,
        reward_funcs=reward_against_reference,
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
