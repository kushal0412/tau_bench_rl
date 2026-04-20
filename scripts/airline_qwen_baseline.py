#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tau2 import TextRunConfig
from tau2.metrics.agent_metrics import compute_metrics
from tau2.runner import run_domain


def _parse_json_arg(raw: str | None, *, default: dict[str, Any] | None = None) -> dict[str, Any]:
    if raw is None or raw.strip() == "":
        return dict(default or {})
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object, got: {type(value).__name__}")
    return value


def _build_openai_compatible_args(
    *,
    base_args: dict[str, Any],
    api_base: str | None,
    api_key: str | None,
    max_tokens: int | None,
    parallel_tool_calls: bool,
    extra_body: dict[str, Any] | None,
) -> dict[str, Any]:
    llm_args = dict(base_args)
    if api_base:
        llm_args["api_base"] = api_base.rstrip("/")
    if api_key:
        llm_args["api_key"] = api_key
    if max_tokens is not None:
        llm_args["max_tokens"] = max_tokens
    llm_args["parallel_tool_calls"] = parallel_tool_calls
    if extra_body:
        llm_args["extra_body"] = extra_body
    return llm_args


def _format_metrics(metrics: Any) -> dict[str, Any]:
    return {
        "avg_reward": metrics.avg_reward,
        "avg_agent_cost": metrics.avg_agent_cost,
        "total_simulations": metrics.total_simulations,
        "total_tasks": metrics.total_tasks,
        "infra_error_count": metrics.infra_error_count,
        "pass_hat_ks": metrics.pass_hat_ks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a Tau2 airline baseline with an OpenAI-compatible HF Qwen endpoint."
    )
    parser.add_argument("--domain", default="airline")
    parser.add_argument("--task-split-name", default="test")
    parser.add_argument("--task-ids", nargs="*", default=None)
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--save-to", default="airline_qwen_baseline")
    parser.add_argument("--agent-model", default="openai/Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--user-model", default="openai/gpt-4.1-2025-04-14")
    parser.add_argument("--agent-llm-args-json", default='{"temperature": 0.0}')
    parser.add_argument("--user-llm-args-json", default='{"temperature": 0.0}')
    parser.add_argument("--agent-api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--agent-api-key", default="EMPTY")
    parser.add_argument("--user-api-base", default=None)
    parser.add_argument("--user-api-key", default=None)
    parser.add_argument("--agent-max-tokens", type=int, default=1024)
    parser.add_argument("--user-max-tokens", type=int, default=None)
    parser.add_argument("--agent-extra-body-json", default=None)
    parser.add_argument("--user-extra-body-json", default=None)
    parser.add_argument(
        "--parallel-tool-calls",
        action="store_true",
        help="Enable parallel tool calls at the OpenAI-compatible endpoint.",
    )
    args = parser.parse_args()

    agent_base_args = _parse_json_arg(args.agent_llm_args_json, default={"temperature": 0.0})
    user_base_args = _parse_json_arg(args.user_llm_args_json, default={"temperature": 0.0})
    agent_extra_body = _parse_json_arg(args.agent_extra_body_json)
    user_extra_body = _parse_json_arg(args.user_extra_body_json)

    config = TextRunConfig(
        domain=args.domain,
        task_split_name=args.task_split_name,
        task_ids=args.task_ids,
        num_trials=args.num_trials,
        num_tasks=args.num_tasks,
        max_concurrency=args.max_concurrency,
        seed=args.seed,
        save_to=args.save_to,
        agent="llm_agent",
        user="user_simulator",
        llm_agent=args.agent_model,
        llm_user=args.user_model,
        llm_args_agent=_build_openai_compatible_args(
            base_args=agent_base_args,
            api_base=args.agent_api_base,
            api_key=args.agent_api_key,
            max_tokens=args.agent_max_tokens,
            parallel_tool_calls=args.parallel_tool_calls,
            extra_body=agent_extra_body,
        ),
        llm_args_user=_build_openai_compatible_args(
            base_args=user_base_args,
            api_base=args.user_api_base,
            api_key=args.user_api_key,
            max_tokens=args.user_max_tokens,
            parallel_tool_calls=args.parallel_tool_calls,
            extra_body=user_extra_body,
        ),
    )

    results = run_domain(config)
    metrics = compute_metrics(results)
    summary = _format_metrics(metrics)

    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.save_to:
        results_path = Path("data/simulations") / args.save_to / "results.json"
        if results_path.exists():
            summary_path = results_path.parent / "metrics_summary.json"
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            print(f"\nSaved metrics summary to {summary_path}")


if __name__ == "__main__":
    main()
