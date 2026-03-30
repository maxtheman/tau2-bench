#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Optional

from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.data_model.message import AssistantMessage, Message, SystemMessage
from tau2.registry import registry
from tau2.utils.llm_utils import generate, to_tau2_messages

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE_ROOT = REPO_ROOT.parent

DEFAULT_AIRLINE_RESULTS = Path(
    REPO_ROOT
    / "data/tau2/results/final/o4-mini-2025-04-16_airline_default_gpt-4.1-2025-04-14_4trials.json"
)
DEFAULT_TELECOM_RESULTS = Path(
    REPO_ROOT
    / "data/tau2/results/final/o4-mini-2025-04-16_telecom_default_gpt-4.1-2025-04-14_4trials.json"
)
DEFAULT_MODEL = str(WORKSPACE_ROOT / "models/NexVeridian-Qwen3.5-27B-4bit")
DEFAULT_OUTPUT_DIR = str(WORKSPACE_ROOT / "research/results/runtime_bench/default")


@dataclass
class WorkloadTurn:
    workload_id: str
    domain: str
    reference_task_id: str
    turn_index: int
    messages: list[Message]
    reference_message: AssistantMessage


def _load_first_simulation(result_path: Path, task_id: str) -> dict:
    payload = json.loads(result_path.read_text())
    for simulation in payload["simulations"]:
        if str(simulation["task_id"]) == task_id:
            return simulation
    raise ValueError(f"Task {task_id} not found in {result_path}")


def _select_assistant_turn_positions(
    assistant_turns: list[int],
    max_turns: Optional[int],
) -> list[int]:
    if max_turns is None or max_turns <= 0 or len(assistant_turns) <= max_turns:
        return assistant_turns
    if max_turns == 1:
        return [assistant_turns[-1]]

    chosen: list[int] = []
    last_position = None
    for slot in range(max_turns):
        position = round(slot * (len(assistant_turns) - 1) / (max_turns - 1))
        if position == last_position:
            continue
        chosen.append(assistant_turns[position])
        last_position = position
    return sorted(set(chosen))


def _build_agent_turns(
    *,
    domain: str,
    result_path: Path,
    task_id: str,
    max_turns: Optional[int],
) -> list[WorkloadTurn]:
    simulation = _load_first_simulation(result_path, task_id)
    history = to_tau2_messages(simulation["messages"])
    assistant_positions = [
        index for index, message in enumerate(history) if isinstance(message, AssistantMessage)
    ]
    selected_positions = _select_assistant_turn_positions(assistant_positions, max_turns)

    environment = registry.get_env_constructor(domain)()
    system_prompt = SYSTEM_PROMPT.format(
        domain_policy=environment.get_policy(),
        agent_instruction=AGENT_INSTRUCTION,
    )
    system_message = SystemMessage(role="system", content=system_prompt)

    turns: list[WorkloadTurn] = []
    for turn_index, message_position in enumerate(selected_positions):
        reference_message = history[message_position]
        turns.append(
            WorkloadTurn(
                workload_id=f"{domain}:{task_id}",
                domain=domain,
                reference_task_id=str(task_id),
                turn_index=turn_index,
                messages=[system_message, *history[:message_position]],
                reference_message=reference_message,
            )
        )
    return turns


def _build_workloads(max_turns: Optional[int]) -> list[list[WorkloadTurn]]:
    airline_turns = _build_agent_turns(
        domain="airline",
        result_path=DEFAULT_AIRLINE_RESULTS,
        task_id="3",
        max_turns=max_turns,
    )
    telecom_turns = _build_agent_turns(
        domain="telecom",
        result_path=DEFAULT_TELECOM_RESULTS,
        task_id="[mobile_data_issue]airplane_mode_on|data_mode_off[PERSONA:None]",
        max_turns=max_turns,
    )
    return [airline_turns, telecom_turns]


def _filter_workloads(
    workloads: list[list[WorkloadTurn]],
    allowed_domains: set[str],
) -> list[list[WorkloadTurn]]:
    filtered = [workload for workload in workloads if workload and workload[0].domain in allowed_domains]
    if not filtered:
        raise ValueError(f"No workloads match requested domains: {sorted(allowed_domains)}")
    return filtered


def _duplicate_workloads(
    workloads: list[list[WorkloadTurn]],
    copies: int,
) -> list[list[WorkloadTurn]]:
    duplicated: list[list[WorkloadTurn]] = []
    for copy_index in range(copies):
        for workload in workloads:
            new_workload: list[WorkloadTurn] = []
            for turn in workload:
                new_workload.append(
                    WorkloadTurn(
                        workload_id=f"{turn.workload_id}#copy{copy_index}",
                        domain=turn.domain,
                        reference_task_id=turn.reference_task_id,
                        turn_index=turn.turn_index,
                        messages=turn.messages,
                        reference_message=turn.reference_message,
                    )
                )
            duplicated.append(new_workload)
    return duplicated


def _iter_round_robin(workloads: list[list[WorkloadTurn]]):
    active = [list(workload) for workload in workloads]
    while any(active):
        for workload in active:
            if workload:
                yield workload.pop(0)


def _tool_name_list(message: AssistantMessage) -> list[str]:
    if not message.tool_calls:
        return []
    return [tool_call.name for tool_call in message.tool_calls]


def _mean_or_none(values: list[float | int | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return mean(present)


def _run_benchmark(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    details_path = output_dir / "details.jsonl"

    base_workloads = _build_workloads(args.max_assistant_turns)
    base_workloads = _filter_workloads(base_workloads, set(args.domains))
    workloads = _duplicate_workloads(base_workloads, args.workload_copies)
    domain_tools = {
        "airline": registry.get_env_constructor("airline")().get_tools(),
        "telecom": registry.get_env_constructor("telecom")().get_tools(),
    }

    records: list[dict] = []
    with details_path.open("w", encoding="utf-8") as detail_file:
        for max_kv_size in args.max_kv_sizes:
            for turn in _iter_round_robin(workloads):
                for repeat_index in range(args.repeat_each_turn):
                    record = {
                        "timestamp": datetime.now().isoformat(),
                        "domain": turn.domain,
                        "reference_task_id": turn.reference_task_id,
                        "workload_id": turn.workload_id,
                        "turn_index": turn.turn_index,
                        "repeat_index": repeat_index,
                        "max_kv_size": max_kv_size,
                    }
                    try:
                        response = generate(
                            model=args.model,
                            messages=turn.messages,
                            tools=domain_tools[turn.domain],
                            tool_choice="auto",
                            call_name=f"runtime_bench_{turn.domain}",
                            max_tokens=args.max_tokens,
                            max_kv_size=max_kv_size,
                            prefill_step_size=args.prefill_step_size,
                            temperature=args.temperature,
                            enable_thinking=False,
                            runtime_prompt_cache_size=args.runtime_prompt_cache_size,
                            runtime_prompt_cache_bytes=args.runtime_prompt_cache_bytes,
                            runtime_prompt_cache_codec=args.runtime_prompt_cache_codec,
                            runtime_session_id=f"{turn.workload_id}@kv{max_kv_size}",
                            turboquant_kv=args.turboquant_kv,
                            turboquant_regular_bits=args.turboquant_regular_bits,
                            turboquant_fp16_layers=args.turboquant_fp16_layers,
                            turboquant_sketch_dim=args.turboquant_sketch_dim,
                            turboquant_buffer_size=args.turboquant_buffer_size,
                            turboquant_start=args.turboquant_start,
                            turboquant_seed=args.turboquant_seed,
                        )
                    except Exception as exc:
                        record.update(
                            {
                                "error_type": type(exc).__name__,
                                "error_message": str(exc),
                            }
                        )
                        if args.abort_on_error:
                            detail_file.write(json.dumps(record) + "\n")
                            detail_file.flush()
                            records.append(record)
                            raise
                    else:
                        raw_data = response.raw_data or {}
                        record.update(
                            {
                                "prompt_tokens": raw_data.get("prompt_tokens"),
                                "prompt_tokens_processed": raw_data.get("prompt_tokens_processed"),
                                "cached_prompt_tokens": raw_data.get("cached_prompt_tokens"),
                                "cache_source": raw_data.get("cache_source"),
                                "cache_entries": raw_data.get("shared_prompt_cache_entries"),
                                "cache_bytes": raw_data.get("shared_prompt_cache_bytes"),
                                "cache_codec": raw_data.get("shared_prompt_cache_codec"),
                                "generation_tokens": raw_data.get("generation_tokens"),
                                "prompt_tps": raw_data.get("prompt_tps"),
                                "generation_tps": raw_data.get("generation_tps"),
                                "peak_memory_gb": raw_data.get("peak_memory_gb"),
                                "generation_time_seconds": response.generation_time_seconds,
                                "finish_reason": raw_data.get("finish_reason"),
                                "tool_choice_unmet": raw_data.get("tool_choice_unmet", False),
                                "emitted_tool_calls": _tool_name_list(response),
                                "reference_tool_calls": _tool_name_list(turn.reference_message),
                                "emitted_content_len": len(response.content or ""),
                                "reference_content_len": len(turn.reference_message.content or ""),
                            }
                        )
                    detail_file.write(json.dumps(record) + "\n")
                    detail_file.flush()
                    records.append(record)

    summary = {
        "model": args.model,
        "max_kv_sizes": args.max_kv_sizes,
        "workload_copies": args.workload_copies,
        "max_assistant_turns": args.max_assistant_turns,
        "runtime_prompt_cache_codec": args.runtime_prompt_cache_codec,
        "turboquant": {
            "enabled": args.turboquant_kv,
            "regular_bits": args.turboquant_regular_bits,
            "fp16_layers": args.turboquant_fp16_layers,
            "sketch_dim": args.turboquant_sketch_dim,
            "buffer_size": args.turboquant_buffer_size,
            "start": args.turboquant_start,
            "seed": args.turboquant_seed,
        },
        "records": len(records),
        "by_kv_size": [],
    }

    for max_kv_size in args.max_kv_sizes:
        kv_records = [record for record in records if record["max_kv_size"] == max_kv_size]
        summary["by_kv_size"].append(
            {
                "max_kv_size": max_kv_size,
                "requests": len(kv_records),
                "errors": sum(1 for record in kv_records if record.get("error_type")),
                "avg_prompt_tokens": _mean_or_none(
                    [record.get("prompt_tokens") for record in kv_records]
                ),
                "avg_prompt_tokens_processed": _mean_or_none(
                    [record.get("prompt_tokens_processed") for record in kv_records]
                ),
                "avg_cached_prompt_tokens": _mean_or_none(
                    [record.get("cached_prompt_tokens") for record in kv_records]
                ),
                "cache_hit_rate": sum(
                    1 for record in kv_records if (record.get("cached_prompt_tokens") or 0) > 0
                )
                / max(len(kv_records), 1),
                "avg_generation_time_seconds": _mean_or_none(
                    [record.get("generation_time_seconds") for record in kv_records]
                ),
                "avg_prompt_tps": _mean_or_none(
                    [record.get("prompt_tps") for record in kv_records]
                ),
                "avg_generation_tps": _mean_or_none(
                    [record.get("generation_tps") for record in kv_records]
                ),
                "avg_peak_memory_gb": _mean_or_none(
                    [record.get("peak_memory_gb") for record in kv_records]
                ),
                "max_cache_bytes": max(
                    [record.get("cache_bytes") or 0 for record in kv_records], default=0
                ),
                "cache_source_counts": dict(
                    Counter(
                        record.get("cache_source") or "unknown" for record in kv_records
                    )
                ),
                "tool_choice_unmet_rate": sum(
                    1 for record in kv_records if record.get("tool_choice_unmet")
                )
                / max(len(kv_records), 1),
            }
        )

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay representative agent turns through the direct MLX runtime and collect throughput/reliability metrics."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-kv-sizes", nargs="+", type=int, default=[4096, 8192])
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=["airline", "telecom"],
        default=["airline", "telecom"],
    )
    parser.add_argument("--max-assistant-turns", type=int, default=4)
    parser.add_argument("--workload-copies", type=int, default=1)
    parser.add_argument("--repeat-each-turn", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--runtime-prompt-cache-size", type=int, default=32)
    parser.add_argument("--runtime-prompt-cache-bytes", type=int, default=None)
    parser.add_argument("--runtime-prompt-cache-codec", default="identity")
    parser.add_argument("--turboquant-kv", action="store_true")
    parser.add_argument("--turboquant-regular-bits", type=int, default=3)
    parser.add_argument("--turboquant-fp16-layers", type=int, default=1)
    parser.add_argument("--turboquant-sketch-dim", type=int, default=64)
    parser.add_argument("--turboquant-buffer-size", type=int, default=128)
    parser.add_argument("--turboquant-start", type=int, default=1024)
    parser.add_argument("--turboquant-seed", type=int, default=0)
    parser.add_argument("--abort-on-error", action="store_true")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = _run_benchmark(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
