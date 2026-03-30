#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
REPO_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE_ROOT = REPO_ROOT.parent

from tau2.data_model.message import AssistantMessage, ParticipantMessageBase, UserMessage
from tau2.data_model.simulation import Results, TextRunConfig
from tau2.evaluator.evaluator import EvaluationType
from tau2.runner.batch import run_tasks as run_batch_tasks
from tau2.runner.helpers import get_tasks
from tau2.utils.utils import DATA_DIR

DEFAULT_MODEL = str(WORKSPACE_ROOT / "models/NexVeridian-Qwen3.5-27B-4bit")
DEFAULT_OUTPUT_ROOT = WORKSPACE_ROOT / "research/results/agentic_codec_compare_v1"
DEFAULT_TASKS = {
    "airline": ["3"],
    "telecom": ["[mobile_data_issue]airplane_mode_on|data_mode_off[PERSONA:None]"],
}


@dataclass(frozen=True)
class CaseSpec:
    domain: str
    task_id: str
    codec: str

    @property
    def task_slug(self) -> str:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", self.task_id).strip("_").lower()
        return slug[:80] or "task"

    @property
    def case_id(self) -> str:
        return f"{self.domain}__{self.task_slug}__{self.codec}"


def _runtime_metrics(messages: Iterable[ParticipantMessageBase]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for message in messages:
        raw_data = message.raw_data
        if not isinstance(raw_data, dict):
            continue
        if "shared_prompt_cache_codec" not in raw_data:
            continue
        role = "assistant" if isinstance(message, AssistantMessage) else "user"
        records.append(
            {
                "role": role,
                "prompt_tokens": raw_data.get("prompt_tokens") or 0,
                "prompt_tokens_processed": raw_data.get("prompt_tokens_processed") or 0,
                "cached_prompt_tokens": raw_data.get("cached_prompt_tokens") or 0,
                "generation_tokens": raw_data.get("generation_tokens") or 0,
                "generation_time_seconds": message.generation_time_seconds or 0.0,
                "peak_memory_gb": raw_data.get("peak_memory_gb"),
                "cache_bytes": raw_data.get("shared_prompt_cache_bytes"),
                "cache_entries": raw_data.get("shared_prompt_cache_entries"),
                "cache_codec": raw_data.get("shared_prompt_cache_codec"),
                "cache_source": raw_data.get("cache_source"),
                "tool_retry_applied": bool(raw_data.get("tool_retry_applied")),
                "tool_choice_unmet": bool(raw_data.get("tool_choice_unmet")),
            }
        )

    def aggregate(subset: list[dict[str, Any]]) -> dict[str, Any]:
        prompt_tokens = sum(record["prompt_tokens"] for record in subset)
        prompt_tokens_processed = sum(
            record["prompt_tokens_processed"] for record in subset
        )
        cached_prompt_tokens = sum(record["cached_prompt_tokens"] for record in subset)
        generation_tokens = sum(record["generation_tokens"] for record in subset)
        generation_times = [record["generation_time_seconds"] for record in subset]
        peak_memories = [
            record["peak_memory_gb"]
            for record in subset
            if record["peak_memory_gb"] is not None
        ]
        cache_bytes = [
            record["cache_bytes"] for record in subset if record["cache_bytes"] is not None
        ]
        cache_entries = [
            record["cache_entries"]
            for record in subset
            if record["cache_entries"] is not None
        ]
        calls = len(subset)
        cache_hit_calls = sum(
            1 for record in subset if record["cached_prompt_tokens"] > 0
        )
        return {
            "calls": calls,
            "cache_hit_calls": cache_hit_calls,
            "cache_hit_rate_calls": (
                cache_hit_calls / calls if calls else None
            ),
            "total_prompt_tokens": prompt_tokens,
            "total_prompt_tokens_processed": prompt_tokens_processed,
            "total_cached_prompt_tokens": cached_prompt_tokens,
            "prompt_token_savings_rate": (
                1.0 - (prompt_tokens_processed / prompt_tokens)
                if prompt_tokens
                else None
            ),
            "total_generation_tokens": generation_tokens,
            "total_generation_time_seconds": sum(generation_times),
            "mean_generation_time_seconds": (
                mean(generation_times) if generation_times else None
            ),
            "max_peak_memory_gb": max(peak_memories) if peak_memories else None,
            "max_cache_bytes": max(cache_bytes) if cache_bytes else None,
            "max_cache_entries": max(cache_entries) if cache_entries else None,
            "tool_retry_calls": sum(
                1 for record in subset if record["tool_retry_applied"]
            ),
            "tool_choice_unmet_calls": sum(
                1 for record in subset if record["tool_choice_unmet"]
            ),
            "cache_sources": sorted(
                {record["cache_source"] for record in subset if record["cache_source"]}
            ),
            "cache_codecs": sorted(
                {record["cache_codec"] for record in subset if record["cache_codec"]}
            ),
        }

    assistant_records = [record for record in records if record["role"] == "assistant"]
    user_records = [record for record in records if record["role"] == "user"]
    return {
        "all": aggregate(records),
        "assistant": aggregate(assistant_records),
        "user": aggregate(user_records),
    }


def _case_summary(results: Results, spec: CaseSpec, run_name: str, result_path: Path) -> dict[str, Any]:
    simulation = results.simulations[0]
    messages = simulation.get_messages()
    runtime_summary = _runtime_metrics(
        message
        for message in messages
        if isinstance(message, (AssistantMessage, UserMessage))
    )
    return {
        "case_id": spec.case_id,
        "domain": spec.domain,
        "task_id": spec.task_id,
        "codec": spec.codec,
        "run_name": run_name,
        "result_path": str(result_path),
        "simulation_id": simulation.id,
        "reward": simulation.reward_info.reward if simulation.reward_info else None,
        "termination_reason": simulation.termination_reason,
        "duration_seconds": simulation.duration,
        "num_messages": len(messages),
        "agent_cost": simulation.agent_cost,
        "user_cost": simulation.user_cost,
        "agent_llm_args": results.info.agent_info.llm_args,
        "user_llm_args": results.info.user_info.llm_args,
        "runtime": runtime_summary,
    }


def _compare_cases(case_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for summary in case_summaries:
        key = (summary["domain"], summary["task_id"])
        grouped.setdefault(key, {})[summary["codec"]] = summary

    comparisons: list[dict[str, Any]] = []
    for (domain, task_id), by_codec in sorted(grouped.items()):
        baseline = by_codec.get("identity")
        experimental = by_codec.get("uniform_int4")
        if baseline is None or experimental is None:
            continue

        def runtime_value(summary: dict[str, Any], *path: str) -> Any:
            value: Any = summary
            for key in path:
                value = value[key]
            return value

        baseline_all = baseline["runtime"]["all"]
        experimental_all = experimental["runtime"]["all"]
        baseline_duration = baseline["duration_seconds"]
        experimental_duration = experimental["duration_seconds"]
        comparisons.append(
            {
                "domain": domain,
                "task_id": task_id,
                "baseline_codec": "identity",
                "experimental_codec": "uniform_int4",
                "reward_baseline": baseline["reward"],
                "reward_experimental": experimental["reward"],
                "reward_delta": (
                    None
                    if baseline["reward"] is None or experimental["reward"] is None
                    else experimental["reward"] - baseline["reward"]
                ),
                "duration_seconds_baseline": baseline_duration,
                "duration_seconds_experimental": experimental_duration,
                "duration_ratio_experimental_vs_baseline": (
                    experimental_duration / baseline_duration
                    if baseline_duration
                    else None
                ),
                "prompt_token_savings_rate_baseline": baseline_all[
                    "prompt_token_savings_rate"
                ],
                "prompt_token_savings_rate_experimental": experimental_all[
                    "prompt_token_savings_rate"
                ],
                "max_cache_bytes_baseline": baseline_all["max_cache_bytes"],
                "max_cache_bytes_experimental": experimental_all["max_cache_bytes"],
                "cache_bytes_ratio_experimental_vs_baseline": (
                    experimental_all["max_cache_bytes"] / baseline_all["max_cache_bytes"]
                    if baseline_all["max_cache_bytes"]
                    else None
                ),
                "mean_generation_time_seconds_baseline": baseline_all[
                    "mean_generation_time_seconds"
                ],
                "mean_generation_time_seconds_experimental": experimental_all[
                    "mean_generation_time_seconds"
                ],
                "mean_generation_time_ratio_experimental_vs_baseline": (
                    experimental_all["mean_generation_time_seconds"]
                    / baseline_all["mean_generation_time_seconds"]
                    if baseline_all["mean_generation_time_seconds"]
                    else None
                ),
            }
        )
    return comparisons


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _make_run_name(output_tag: str, spec: CaseSpec) -> str:
    return f"local_mlx_codec_compare/{output_tag}/{spec.case_id}"


def _make_results_path(run_name: str) -> Path:
    return DATA_DIR / "simulations" / run_name / "results.json"


def _run_case(args: argparse.Namespace) -> dict[str, Any]:
    spec = CaseSpec(domain=args.domain, task_id=args.task_id, codec=args.codec)
    run_name = _make_run_name(args.output_tag, spec)
    result_path = _make_results_path(run_name)
    case_dir = Path(args.output_root) / "cases" / spec.case_id
    case_summary_path = case_dir / "case_summary.json"

    if result_path.exists() and not args.force_rerun:
        results = Results.load(result_path)
    else:
        llm_args_common = {
            "temperature": args.temperature,
            "max_kv_size": args.max_kv_size,
            "prefill_step_size": args.prefill_step_size,
            "runtime_prompt_cache_size": args.runtime_prompt_cache_size,
            "runtime_prompt_cache_bytes": args.runtime_prompt_cache_bytes,
            "runtime_prompt_cache_codec": args.codec,
            "enable_thinking": args.enable_thinking,
            "local_tool_retry": args.local_tool_retry,
            "local_tool_retry_mode": args.local_tool_retry_mode,
            "turboquant_kv": args.turboquant_kv,
            "turboquant_regular_bits": args.turboquant_regular_bits,
            "turboquant_sketch_dim": args.turboquant_sketch_dim,
            "turboquant_buffer_size": args.turboquant_buffer_size,
            "turboquant_start": args.turboquant_start,
            "turboquant_seed": args.turboquant_seed,
        }
        config = TextRunConfig(
            domain=args.domain,
            agent="llm_agent",
            llm_agent=args.model,
            llm_args_agent={
                **llm_args_common,
                "max_tokens": args.agent_max_tokens,
            },
            user="user_simulator",
            llm_user=args.model,
            llm_args_user={
                **llm_args_common,
                "max_tokens": args.user_max_tokens,
            },
            task_ids=[args.task_id],
            num_trials=1,
            seed=args.seed,
            max_steps=args.max_steps,
            max_errors=args.max_errors,
            max_concurrency=1,
            timeout=args.timeout_seconds,
            save_to=run_name,
            auto_resume=True,
            verbose_logs=args.verbose_logs,
            log_level=args.log_level,
        )
        config.validate()
        task_set_name = config.task_set_name or config.domain
        tasks = get_tasks(
            task_set_name=task_set_name,
            task_split_name=config.task_split_name,
            task_ids=config.task_ids,
            num_tasks=config.num_tasks,
        )
        save_dir = DATA_DIR / "simulations" / run_name
        save_path = save_dir / "results.json"
        results = run_batch_tasks(
            config,
            tasks,
            save_path=save_path,
            save_dir=save_dir,
            evaluation_type=EvaluationType(args.evaluation_type),
            console_display=True,
        )

    summary = _case_summary(results, spec, run_name, result_path)
    _save_json(case_summary_path, summary)
    print(json.dumps(summary, indent=2))
    return summary


def _run_compare(args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    case_specs: list[CaseSpec] = []
    for domain in args.domains:
        for task_id in DEFAULT_TASKS[domain]:
            for codec in args.codecs:
                case_specs.append(CaseSpec(domain=domain, task_id=task_id, codec=codec))

    case_summaries: list[dict[str, Any]] = []
    for spec in case_specs:
        case_summary_path = output_root / "cases" / spec.case_id / "case_summary.json"
        if case_summary_path.exists() and not args.force_rerun:
            case_summaries.append(json.loads(case_summary_path.read_text(encoding="utf-8")))
            continue

        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "run-case",
            "--domain",
            spec.domain,
            "--task-id",
            spec.task_id,
            "--codec",
            spec.codec,
            "--model",
            args.model,
            "--output-root",
            str(output_root),
            "--output-tag",
            args.output_tag,
            "--max-kv-size",
            str(args.max_kv_size),
            "--prefill-step-size",
            str(args.prefill_step_size),
            "--runtime-prompt-cache-size",
            str(args.runtime_prompt_cache_size),
            "--agent-max-tokens",
            str(args.agent_max_tokens),
            "--user-max-tokens",
            str(args.user_max_tokens),
            "--temperature",
            str(args.temperature),
            "--seed",
            str(args.seed),
            "--max-steps",
            str(args.max_steps),
            "--max-errors",
            str(args.max_errors),
            "--timeout-seconds",
            str(args.timeout_seconds),
            "--log-level",
            args.log_level,
            "--evaluation-type",
            args.evaluation_type,
            "--local-tool-retry-mode",
            args.local_tool_retry_mode,
        ]
        if args.runtime_prompt_cache_bytes is not None:
            command.extend(
                ["--runtime-prompt-cache-bytes", str(args.runtime_prompt_cache_bytes)]
            )
        if args.enable_thinking:
            command.append("--enable-thinking")
        if args.verbose_logs:
            command.append("--verbose-logs")
        if args.force_rerun:
            command.append("--force-rerun")
        subprocess.run(command, check=True)
        case_summaries.append(json.loads(case_summary_path.read_text(encoding="utf-8")))

    aggregate = {
        "model": args.model,
        "max_kv_size": args.max_kv_size,
        "prefill_step_size": args.prefill_step_size,
        "runtime_prompt_cache_size": args.runtime_prompt_cache_size,
        "runtime_prompt_cache_bytes": args.runtime_prompt_cache_bytes,
        "agent_max_tokens": args.agent_max_tokens,
        "user_max_tokens": args.user_max_tokens,
        "temperature": args.temperature,
        "enable_thinking": args.enable_thinking,
        "domains": args.domains,
        "codecs": args.codecs,
        "case_summaries": case_summaries,
        "comparisons": _compare_cases(case_summaries),
    }
    _save_json(output_root / "aggregate_summary.json", aggregate)
    print(json.dumps(aggregate, indent=2))
    return aggregate


def _add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--output-tag", default="baseline_vs_uniform_int4")
    parser.add_argument("--max-kv-size", type=int, default=6144)
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument("--runtime-prompt-cache-size", type=int, default=16)
    parser.add_argument("--runtime-prompt-cache-bytes", type=int, default=4000000000)
    parser.add_argument("--agent-max-tokens", type=int, default=384)
    parser.add_argument("--user-max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-errors", type=int, default=10)
    parser.add_argument("--timeout-seconds", type=float, default=3600)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--verbose-logs", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--local-tool-retry", action="store_true")
    parser.add_argument(
        "--local-tool-retry-mode",
        choices=["full", "salvage_only", "off"],
        default="off",
    )
    parser.add_argument("--turboquant-kv", action="store_true")
    parser.add_argument("--turboquant-regular-bits", type=int, default=3)
    parser.add_argument("--turboquant-sketch-dim", type=int, default=64)
    parser.add_argument("--turboquant-buffer-size", type=int, default=128)
    parser.add_argument("--turboquant-start", type=int, default=1024)
    parser.add_argument("--turboquant-seed", type=int, default=0)
    parser.add_argument(
        "--evaluation-type",
        choices=[evaluation_type.value for evaluation_type in EvaluationType],
        default=EvaluationType.ALL.value,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run matched direct-MLX tau tasks with different prompt-cache codecs."
    )
    subparsers = parser.add_subparsers(dest="command", required=False)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Run all configured codec/task cases in isolated subprocesses and aggregate the results.",
    )
    _add_shared_arguments(compare_parser)
    compare_parser.add_argument(
        "--domains",
        nargs="+",
        choices=sorted(DEFAULT_TASKS.keys()),
        default=sorted(DEFAULT_TASKS.keys()),
    )
    compare_parser.add_argument(
        "--codecs",
        nargs="+",
        default=["identity", "uniform_int4"],
    )

    run_case_parser = subparsers.add_parser(
        "run-case",
        help="Run one codec/task case.",
    )
    _add_shared_arguments(run_case_parser)
    run_case_parser.add_argument("--domain", choices=sorted(DEFAULT_TASKS.keys()), required=True)
    run_case_parser.add_argument("--task-id", required=True)
    run_case_parser.add_argument("--codec", required=True)

    args = parser.parse_args()
    if args.command is None:
        args.command = "compare"
        args.domains = sorted(DEFAULT_TASKS.keys())
        args.codecs = ["identity", "uniform_int4"]
    return args


def main() -> None:
    args = parse_args()
    if args.command == "run-case":
        _run_case(args)
        return
    _run_compare(args)


if __name__ == "__main__":
    main()
