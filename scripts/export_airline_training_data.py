#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.data_model.message import AssistantMessage, Message, ToolMessage, UserMessage
from tau2.data_model.simulation import Results
from tau2.runner import build_environment
from tau2.utils.llm_utils import to_litellm_messages


def _jsonl_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def _load_split_mapping(domain: str) -> dict[str, list[str]]:
    split_path = Path("data") / "tau2" / "domains" / domain / "split_tasks.json"
    return json.loads(split_path.read_text())


def _assistant_target_text(message: AssistantMessage) -> str:
    if message.tool_calls:
        payload = {
            "content": message.content,
            "tool_calls": [
                {
                    "name": tool_call.name,
                    "arguments": tool_call.arguments,
                }
                for tool_call in message.tool_calls
            ],
        }
        return json.dumps(payload, ensure_ascii=True, sort_keys=True)
    return message.content or ""


def _serialize_history(system_prompt: str, history: list[Message]) -> str:
    blocks = [f"SYSTEM:\n{system_prompt.strip()}"]
    for message in history:
        if isinstance(message, UserMessage):
            blocks.append(f"USER:\n{message.content or ''}")
        elif isinstance(message, ToolMessage):
            label = f"TOOL[{message.id}]"
            blocks.append(f"{label}:\n{message.content or ''}")
        elif isinstance(message, AssistantMessage):
            if message.tool_calls:
                tool_payload = [
                    {"name": tool_call.name, "arguments": tool_call.arguments}
                    for tool_call in message.tool_calls
                ]
                blocks.append(
                    "ASSISTANT_TOOL_CALL:\n"
                    + json.dumps(tool_payload, ensure_ascii=True, sort_keys=True)
                )
            else:
                blocks.append(f"ASSISTANT:\n{message.content or ''}")
        else:
            blocks.append(
                f"{message.role}:\n{getattr(message, 'content', '') or ''}"
            )
    blocks.append("ASSISTANT:\n")
    return "\n\n".join(blocks)


def _is_successful_reward(reward: float | None, min_reward: float) -> bool:
    return reward is not None and reward >= min_reward


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export SFT and GRPO-friendly datasets from Tau2 airline results."
    )
    parser.add_argument("--results-path", required=True)
    parser.add_argument("--domain", default="airline")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-split-name", default="train")
    parser.add_argument("--eval-split-name", default="test")
    parser.add_argument("--min-reward", type=float, default=1.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = Results.load(Path(args.results_path))
    split_mapping = _load_split_mapping(args.domain)
    train_task_ids = set(split_mapping[args.train_split_name])
    eval_task_ids = set(split_mapping[args.eval_split_name])

    environment = build_environment(args.domain)
    tools = [tool.openai_schema for tool in environment.get_tools()]
    system_prompt = SYSTEM_PROMPT.format(
        domain_policy=results.info.environment_info.policy,
        agent_instruction=AGENT_INSTRUCTION,
    )

    sft_rows = {"train": [], "eval": []}
    grpo_rows = {"train": [], "eval": []}

    for sim in results.simulations:
        reward = sim.reward_info.reward if sim.reward_info else None
        if not _is_successful_reward(reward, args.min_reward):
            continue

        if sim.task_id in train_task_ids:
            split_name = "train"
        elif sim.task_id in eval_task_ids:
            split_name = "eval"
        else:
            continue

        history: list[Message] = []
        for turn_idx, message in enumerate(sim.get_messages()):
            if isinstance(message, AssistantMessage):
                sft_messages = to_litellm_messages(
                    [
                        *history,
                        message,
                    ]
                )
                sft_rows[split_name].append(
                    {
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            *sft_messages,
                        ],
                        "tools": tools,
                        "task_id": sim.task_id,
                        "trial": sim.trial,
                        "turn_idx": turn_idx,
                    }
                )
                grpo_rows[split_name].append(
                    {
                        "prompt": _serialize_history(system_prompt, history),
                        "reference_completion": _assistant_target_text(message),
                        "expected_tool_names": [
                            tool_call.name for tool_call in (message.tool_calls or [])
                        ],
                        "task_id": sim.task_id,
                        "trial": sim.trial,
                        "turn_idx": turn_idx,
                    }
                )
            history.append(message)

    _jsonl_write(output_dir / "sft_train.jsonl", sft_rows["train"])
    _jsonl_write(output_dir / "sft_eval.jsonl", sft_rows["eval"])
    _jsonl_write(output_dir / "grpo_train.jsonl", grpo_rows["train"])
    _jsonl_write(output_dir / "grpo_eval.jsonl", grpo_rows["eval"])

    summary = {
        "results_path": str(args.results_path),
        "domain": args.domain,
        "train_sft_examples": len(sft_rows["train"]),
        "eval_sft_examples": len(sft_rows["eval"]),
        "train_grpo_examples": len(grpo_rows["train"]),
        "eval_grpo_examples": len(grpo_rows["eval"]),
        "min_reward": args.min_reward,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
