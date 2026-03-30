import json
import logging
import os
import re
import time
import uuid
import warnings
from copy import deepcopy
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx
from loguru import logger

try:
    import litellm
    from litellm import completion, completion_cost
    from litellm.caching.caching import Cache
    from litellm.main import ModelResponse, Usage
except ModuleNotFoundError:
    litellm = None
    completion = None
    completion_cost = None
    Cache = None
    ModelResponse = Any
    Usage = Any

try:
    import mlx.core as mx
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
except ModuleNotFoundError:
    mx = None
    make_logits_processors = None
    make_sampler = None

from tau2.config import (
    DEFAULT_LLM_CACHE_TYPE,
    DEFAULT_MAX_RETRIES,
    LLM_CACHE_ENABLED,
    REDIS_CACHE_TTL,
    REDIS_CACHE_VERSION,
    REDIS_HOST,
    REDIS_PASSWORD,
    REDIS_PORT,
    REDIS_PREFIX,
    USE_LANGFUSE,
)
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    ParticipantMessageBase,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool
from tau2.utils.mlx_runtime import (
    get_local_mlx_runtime,
    local_mlx_turboquant_backend,
)
from tau2.utils.mlx_turboquant import TurboQuantSettings
from tau2.utils.tools import parse_action_string

# Suppress Pydantic serialization warnings from LiteLLM
# These occur due to type mismatches between streaming and non-streaming response types
warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings:",
    category=UserWarning,
)

# Context variable to store the directory where LLM debug logs should be written
llm_log_dir: ContextVar[Optional[Path]] = ContextVar("llm_log_dir", default=None)

# Context variable to store the LLM logging mode ("all" or "latest")
llm_log_mode: ContextVar[str] = ContextVar("llm_log_mode", default="latest")

# litellm._turn_on_debug()

warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings:",
    category=UserWarning,
)

if litellm is not None:
    # Configure httpx connection limits for LiteLLM
    httpx_limits = httpx.Limits(max_keepalive_connections=5, max_connections=10)
    litellm.client_session = httpx.Client(limits=httpx_limits)
    litellm.aclient_session = httpx.AsyncClient(limits=httpx_limits)

    logging.getLogger("LiteLLM").setLevel(logging.WARNING)

    if USE_LANGFUSE:
        litellm.success_callback = ["langfuse"]
    else:
        litellm.success_callback = []

    litellm.drop_params = True

    if LLM_CACHE_ENABLED:
        if DEFAULT_LLM_CACHE_TYPE == "redis":
            logger.info(f"LiteLLM: Using Redis cache at {REDIS_HOST}:{REDIS_PORT}")
            litellm.cache = Cache(
                type=DEFAULT_LLM_CACHE_TYPE,
                host=REDIS_HOST,
                port=REDIS_PORT,
                password=REDIS_PASSWORD,
                namespace=f"{REDIS_PREFIX}:{REDIS_CACHE_VERSION}:litellm",
                ttl=REDIS_CACHE_TTL,
            )
        elif DEFAULT_LLM_CACHE_TYPE == "local":
            logger.info("LiteLLM: Using local cache")
            litellm.cache = Cache(
                type="local",
                ttl=REDIS_CACHE_TTL,
            )
        else:
            raise ValueError(
                f"Invalid cache type: {DEFAULT_LLM_CACHE_TYPE}. Should be 'redis' or 'local'"
            )
        litellm.enable_cache()
    else:
        logger.info("LiteLLM: Cache is disabled")
        litellm.disable_cache()
else:
    logger.info("LiteLLM not available; local MLX backends only")

_LOCAL_MLX_TOOL_CALLING_GUIDANCE = """
<tool_calling_backend>
You are using a local backend with native tool calling.
- If the needed information or action requires a listed tool, use that tool instead of describing what you would do.
- Never claim that a relevant tool is unavailable without first checking the provided function list.
- Do not narrate, promise, or explain a future tool call. If a tool is needed, call it immediately.
- Do not represent tool calls as JSON.
- When calling a tool, emit only the native tool call and no trailing explanation.
- When not calling a tool, respond with normal plain text.
</tool_calling_backend>
""".strip()

_LOCAL_MLX_TOOL_RETRY_GUIDANCE = """
<tool_calling_retry>
Your previous draft described a future tool action instead of making the tool call.
If a tool is needed, return exactly one immediate tool call now and no user-facing prose.
You may use either the native tool-call format or a single functional call like get_user_details(user_id="example").
</tool_calling_retry>
""".strip()

_LOCAL_MLX_TOOL_SALVAGE_PROMPT = """
You convert assistant planning text into exactly one tool call.
- Use one of the listed function names exactly as written.
- Return exactly one functional tool call like get_user_details(user_id="example") and nothing else.
- If the draft does not clearly identify a single concrete tool call with arguments, return NONE.
""".strip()


def _parse_ft_model_name(model: str) -> str:
    """
    Parse the ft model name from the litellm model name.
    e.g: "ft:gpt-4.1-mini-2025-04-14:sierra::BSQA2TFg" -> "gpt-4.1-mini-2025-04-14"
    """
    pattern = r"ft:(?P<model>[^:]+):(?P<provider>\w+)::(?P<id>\w+)"
    match = re.match(pattern, model)
    if match:
        return match.group("model")
    else:
        return model


def get_response_cost(response: ModelResponse) -> float:
    """
    Get the cost of the response from the litellm completion.
    """
    response.model = _parse_ft_model_name(
        response.model
    )  # FIXME: Check Litellm, passing the model to completion_cost doesn't work.
    try:
        cost = completion_cost(completion_response=response)
    except Exception as e:
        logger.error(e)
        return 0.0
    return cost


def get_response_usage(response: ModelResponse) -> Optional[dict]:
    usage: Optional[Usage] = response.get("usage")
    if usage is None:
        return None
    return {
        "completion_tokens": usage.completion_tokens,
        "prompt_tokens": usage.prompt_tokens,
    }


def _resolve_local_mlx_model_path(model: str) -> Optional[str]:
    candidates = [model]
    if model.startswith("mlx_local://"):
        candidates.insert(0, model.removeprefix("mlx_local://"))
    if model.startswith("mlx://"):
        candidates.insert(0, model.removeprefix("mlx://"))
    if model.startswith("openai//"):
        candidates.insert(0, model.removeprefix("openai//"))

    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.exists():
            return str(path.resolve())
    return None
def _extract_chat_template_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    chat_template_kwargs: dict[str, Any] = {}

    extra_body = kwargs.pop("extra_body", None)
    if isinstance(extra_body, dict):
        maybe_template_kwargs = extra_body.get("chat_template_kwargs")
        if isinstance(maybe_template_kwargs, dict):
            chat_template_kwargs.update(maybe_template_kwargs)

    explicit_template_kwargs = kwargs.pop("chat_template_kwargs", None)
    if isinstance(explicit_template_kwargs, dict):
        chat_template_kwargs.update(explicit_template_kwargs)

    if "enable_thinking" in kwargs:
        chat_template_kwargs["enable_thinking"] = kwargs.pop("enable_thinking")

    return chat_template_kwargs


def _extract_reasoning_content(text: str) -> tuple[Optional[str], str]:
    match = re.match(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", text, re.DOTALL)
    if not match:
        stripped = text.lstrip()
        if "</think>" in stripped:
            reasoning, content = stripped.split("</think>", 1)
            reasoning = reasoning.strip() or None
            return reasoning, content.lstrip()
        return None, text

    reasoning = match.group(1).strip() or None
    content = match.group(2)
    return reasoning, content


def _normalize_local_mlx_system_content(
    content: Any, tools_schema: Optional[list[dict]] = None
) -> Any:
    if not isinstance(content, str):
        return content

    cleaned = re.sub(
        r"\s*Always make sure you generate valid JSON only\.\s*",
        "\n",
        content,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if tools_schema:
        tool_summaries = ["<available_functions>"]
        tool_summaries.append(
            "Use one of these exact function names when a tool is needed. Prefer the closest listed function instead of saying no tool exists."
        )
        for tool in tools_schema:
            function = tool.get("function", tool)
            name = function.get("name")
            if not name:
                continue
            description = (function.get("description") or "").strip().splitlines()[0]
            if description:
                tool_summaries.append(f"- {name}: {description}")
            else:
                tool_summaries.append(f"- {name}")
        tool_summaries.append("</available_functions>")
        cleaned = (
            f"{cleaned}\n\n{_LOCAL_MLX_TOOL_CALLING_GUIDANCE}\n\n"
            + "\n".join(tool_summaries)
        ).strip()

    return cleaned


def _extract_tool_calls_from_text(
    text: str,
    tokenizer: Any,
    tools_schema: Optional[list[dict]],
) -> tuple[Optional[str], Optional[list[ToolCall]]]:
    if not text or not tools_schema:
        return text.strip() or None, None
    if not getattr(tokenizer, "has_tool_calling", False) or tokenizer.tool_parser is None:
        return text.strip() or None, None

    tool_call_start = tokenizer.tool_call_start
    tool_call_end = tokenizer.tool_call_end
    if not tool_call_start or not tool_call_end:
        return text.strip() or None, None

    pattern = re.compile(
        re.escape(tool_call_start) + r"(.*?)" + re.escape(tool_call_end),
        re.DOTALL,
    )
    matches = list(pattern.finditer(text))
    if not matches:
        return text.strip() or None, None

    parsed_tool_calls: list[ToolCall] = []
    for match in matches:
        tool_text = match.group(1).strip()
        if not tool_text:
            continue
        parsed = tokenizer.tool_parser(tool_text, tools_schema)
        parsed_items = parsed if isinstance(parsed, list) else [parsed]
        for item in parsed_items:
            parsed_tool_calls.append(
                ToolCall(
                    id=item.get("id", "") or str(uuid.uuid4()),
                    name=item["name"],
                    arguments=item["arguments"],
                )
            )

    content = pattern.sub("", text).strip() or None
    return content, parsed_tool_calls or None


def _extract_functional_tool_calls_from_text(
    text: Optional[str],
) -> tuple[Optional[str], Optional[list[ToolCall]]]:
    if not text:
        return text, None

    try:
        parsed_message = parse_action_string(text, requestor="assistant")
    except Exception:
        return text, None

    if not parsed_message.tool_calls:
        return text, None

    return parsed_message.content, parsed_message.tool_calls


def _build_mlx_sampler_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    if make_sampler is None or make_logits_processors is None:
        raise ModuleNotFoundError(
            "Direct MLX backend requested, but mlx_lm sampling utilities are unavailable."
        )

    temperature = float(kwargs.pop("temperature", 0.0) or 0.0)
    top_p = float(kwargs.pop("top_p", 0.0) or 0.0)
    top_k = int(kwargs.pop("top_k", 0) or 0)
    min_p = float(kwargs.pop("min_p", 0.0) or 0.0)

    repetition_penalty = kwargs.pop("repetition_penalty", None)
    repetition_context_size = kwargs.pop("repetition_context_size", 20)
    presence_penalty = kwargs.pop("presence_penalty", None)
    presence_context_size = kwargs.pop("presence_context_size", 20)
    frequency_penalty = kwargs.pop("frequency_penalty", None)
    frequency_context_size = kwargs.pop("frequency_context_size", 20)
    logit_bias = kwargs.pop("logit_bias", None)

    return {
        "sampler": make_sampler(
            temp=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
        ),
        "logits_processors": make_logits_processors(
            logit_bias=logit_bias,
            repetition_penalty=repetition_penalty,
            repetition_context_size=repetition_context_size,
            presence_penalty=presence_penalty,
            presence_context_size=presence_context_size,
            frequency_penalty=frequency_penalty,
            frequency_context_size=frequency_context_size,
        ),
    }


def _should_retry_local_tool_call(
    content: Optional[str],
    tool_calls: Optional[list[ToolCall]],
    tools_schema: Optional[list[dict]],
) -> bool:
    if tool_calls or not tools_schema or not content:
        return False

    normalized = content.lower()
    retry_markers = (
        "i'll check",
        "i will check",
        "let me check",
        "let me first",
        "let me start by",
        "i need to check",
        "i need to get",
        "i need to first",
        "first, i need to",
        "i don't have a tool",
        "i do not have a tool",
        "i don't see a tool",
        "i do not see a tool",
        "tool available",
        "tool to directly",
    )
    if any(marker in normalized for marker in retry_markers):
        return True

    future_lookup_markers = (
        "help you check",
        "get the details",
        "look up",
        "using your confirmation number",
        "using your user id",
        "using your reservation",
    )
    if "?" not in normalized and any(
        marker in normalized for marker in future_lookup_markers
    ):
        return True

    return False


def _append_local_tool_retry_guidance(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    retry_messages = deepcopy(messages)
    for message in retry_messages:
        if message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = f"{content}\n\n{_LOCAL_MLX_TOOL_RETRY_GUIDANCE}".strip()
        break
    return retry_messages


def _format_tool_names_for_prompt(tools_schema: Optional[list[dict]]) -> str:
    if not tools_schema:
        return ""
    lines = []
    for tool in tools_schema:
        function = tool.get("function", tool)
        name = function.get("name")
        if not name:
            continue
        description = (function.get("description") or "").strip().splitlines()[0]
        if description:
            lines.append(f"- {name}: {description}")
        else:
            lines.append(f"- {name}")
    return "\n".join(lines)


def _generate_with_mlx(
    model_path: str,
    messages: list[dict],
    tools_schema: Optional[list[dict]],
    tool_choice: Optional[str],
    **kwargs: Any,
) -> AssistantMessage:
    if mx is None:
        raise ModuleNotFoundError(
            "Direct MLX backend requested, but mlx_lm is not installed in this environment."
        )

    runtime_prompt_cache_size = int(kwargs.pop("runtime_prompt_cache_size", 32) or 32)
    runtime_prompt_cache_bytes = kwargs.pop("runtime_prompt_cache_bytes", None)
    runtime_prompt_cache_codec = kwargs.pop("runtime_prompt_cache_codec", "identity")
    runtime_session_id = kwargs.pop("runtime_session_id", None)
    runtime = get_local_mlx_runtime(
        model_path,
        prompt_cache_size=runtime_prompt_cache_size,
        prompt_cache_bytes=runtime_prompt_cache_bytes,
        prompt_cache_codec=runtime_prompt_cache_codec,
    )
    tokenizer = runtime.tokenizer
    chat_template_kwargs = _extract_chat_template_kwargs(kwargs)

    max_tokens = int(kwargs.pop("max_tokens", 256) or 256)
    max_kv_size = kwargs.pop("max_kv_size", None)
    prefill_step_size = int(kwargs.pop("prefill_step_size", 512) or 512)
    kv_bits = kwargs.pop("kv_bits", None)
    kv_group_size = int(kwargs.pop("kv_group_size", 64) or 64)
    quantized_kv_start = int(kwargs.pop("quantized_kv_start", 0) or 0)
    turboquant_kv = bool(kwargs.pop("turboquant_kv", False))
    turboquant_regular_bits = int(kwargs.pop("turboquant_regular_bits", 3) or 3)
    turboquant_fp16_layers = int(kwargs.pop("turboquant_fp16_layers", 1) or 1)
    turboquant_sketch_dim = int(kwargs.pop("turboquant_sketch_dim", 64) or 64)
    turboquant_buffer_size = int(kwargs.pop("turboquant_buffer_size", 128) or 128)
    turboquant_start = int(kwargs.pop("turboquant_start", 1024) or 1024)
    turboquant_seed = int(kwargs.pop("turboquant_seed", 0) or 0)
    prompt_progress_callback = kwargs.pop("prompt_progress_callback", None)
    seed = kwargs.pop("seed", None)
    stop_sequences = kwargs.pop("stop", None)
    kwargs.pop("num_retries", None)
    kwargs.pop("custom_llm_provider", None)
    kwargs.pop("reasoning_effort", None)
    kwargs.pop("api_base", None)
    kwargs.pop("base_url", None)
    kwargs.pop("api_key", None)
    kwargs.pop("timeout", None)
    mlx_kwargs = _build_mlx_sampler_kwargs(kwargs)
    if kwargs:
        logger.debug(f"Ignoring unsupported MLX kwargs: {sorted(kwargs.keys())}")

    if seed is not None:
        mx.random.seed(int(seed))
    runtime_result = runtime.generate_chat(
        messages=messages,
        tools_schema=tools_schema,
        chat_template_kwargs=chat_template_kwargs,
        max_tokens=max_tokens,
        max_kv_size=max_kv_size,
        prefill_step_size=prefill_step_size,
        kv_bits=kv_bits,
        kv_group_size=kv_group_size,
        quantized_kv_start=quantized_kv_start,
        prompt_progress_callback=prompt_progress_callback,
        session_id=runtime_session_id,
        turbo_kv_bits=turboquant_regular_bits if turboquant_kv else None,
        turbo_fp16_layers=turboquant_fp16_layers,
        turboquant_settings=(
            TurboQuantSettings(
                regular_bits=turboquant_regular_bits,
                sketch_dim=turboquant_sketch_dim,
                buffer_size=turboquant_buffer_size,
                conversion_start=turboquant_start,
                seed=turboquant_seed,
            )
            if turboquant_kv
            else None
        ),
        **mlx_kwargs,
    )

    reasoning_content, visible_text = _extract_reasoning_content(
        runtime_result.generated_text
    )
    visible_text, tool_calls = _extract_tool_calls_from_text(
        visible_text, tokenizer, tools_schema
    )
    if not tool_calls:
        visible_text, tool_calls = _extract_functional_tool_calls_from_text(visible_text)

    if stop_sequences:
        stops = [stop_sequences] if isinstance(stop_sequences, str) else stop_sequences
        stop_positions = [
            visible_text.find(stop)
            for stop in stops
            if visible_text is not None and stop and visible_text.find(stop) != -1
        ]
        if stop_positions:
            visible_text = visible_text[: min(stop_positions)].rstrip() or None

    usage = {
        "completion_tokens": int(runtime_result.generation_tokens),
        "prompt_tokens": int(runtime_result.prompt_tokens),
    }
    raw_data = {
        "backend": "mlx_local",
        "model_path": model_path,
        "generated_text": runtime_result.generated_text,
        "reasoning_content": reasoning_content,
        "finish_reason": runtime_result.finish_reason,
        "prompt_tokens": int(runtime_result.prompt_tokens),
        "prompt_tokens_processed": int(runtime_result.prompt_tokens_processed),
        "cached_prompt_tokens": int(runtime_result.cached_tokens),
        "cache_source": runtime_result.cache_source,
        "cache_tokens_after_generation": int(runtime_result.cache_tokens_after_generation),
        "cache_size_bytes_after_generation": int(
            runtime_result.cache_size_bytes_after_generation
        ),
        "shared_prompt_cache_entries": runtime_result.prompt_cache_stats.entries,
        "shared_prompt_cache_bytes": runtime_result.prompt_cache_stats.bytes,
        "shared_prompt_cache_codec": runtime_prompt_cache_codec,
        "turboquant_kv": turboquant_kv,
        "turboquant_backend": (
            local_mlx_turboquant_backend() if turboquant_kv else "disabled"
        ),
        "turboquant_fp16_layers": turboquant_fp16_layers,
        "turboquant_regular_bits": turboquant_regular_bits,
        "turboquant_sketch_dim": turboquant_sketch_dim,
        "turboquant_buffer_size": turboquant_buffer_size,
        "turboquant_start": turboquant_start,
        "runtime_request_index": runtime_result.request_index,
        "runtime_session_id": runtime_result.session_id,
        "generation_tokens": int(runtime_result.generation_tokens),
        "prompt_tps": runtime_result.prompt_tps,
        "generation_tps": runtime_result.generation_tps,
        "peak_memory_gb": runtime_result.peak_memory_gb,
        "tool_calls": [tc.model_dump() for tc in tool_calls] if tool_calls else None,
        "tool_choice": tool_choice,
        "tool_choice_unmet": bool(tool_choice == "required" and not tool_calls),
    }
    generation_time_seconds = runtime_result.duration_seconds

    return AssistantMessage(
        role="assistant",
        content=visible_text,
        tool_calls=tool_calls,
        cost=0.0,
        usage=usage,
        raw_data=raw_data,
        generation_time_seconds=generation_time_seconds,
    )


def _salvage_local_tool_call(
    model_path: str,
    draft_content: str,
    tools_schema: Optional[list[dict]],
    **kwargs: Any,
) -> Optional[AssistantMessage]:
    if not draft_content or not tools_schema:
        return None

    salvage_messages = [
        {"role": "system", "content": _LOCAL_MLX_TOOL_SALVAGE_PROMPT},
        {
            "role": "user",
            "content": (
                "Available functions:\n"
                f"{_format_tool_names_for_prompt(tools_schema)}\n\n"
                "Assistant draft:\n"
                f"{draft_content}"
            ),
        },
    ]

    salvage_kwargs = dict(kwargs)
    salvage_kwargs["temperature"] = 0.0
    salvage_kwargs["max_tokens"] = min(int(salvage_kwargs.get("max_tokens", 128)), 128)
    salvage_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

    salvage_message = _generate_with_mlx(
        model_path,
        salvage_messages,
        tools_schema,
        None,
        **salvage_kwargs,
    )
    if salvage_message.tool_calls:
        salvage_message.raw_data = {
            **(salvage_message.raw_data or {}),
            "tool_salvage_applied": True,
            "tool_salvage_source": draft_content,
        }
        return salvage_message
    return None


def to_tau2_messages(
    messages: list[dict], ignore_roles: set[str] = set()
) -> list[Message]:
    """
    Convert a list of messages from a dictionary to a list of Tau2 messages.
    """
    tau2_messages = []
    for message in messages:
        role = message["role"]
        if role in ignore_roles:
            continue
        if role == "user":
            tau2_messages.append(UserMessage(**message))
        elif role == "assistant":
            tau2_messages.append(AssistantMessage(**message))
        elif role == "tool":
            tau2_messages.append(ToolMessage(**message))
        elif role == "system":
            tau2_messages.append(SystemMessage(**message))
        else:
            raise ValueError(f"Unknown message type: {role}")
    return tau2_messages


def to_litellm_messages(messages: list[Message]) -> list[dict]:
    """
    Convert a list of Tau2 messages to a list of litellm messages.
    """
    litellm_messages = []
    for message in messages:
        if isinstance(message, UserMessage):
            litellm_messages.append({"role": "user", "content": message.content})
        elif isinstance(message, AssistantMessage):
            tool_calls = None
            reasoning_content = None
            if isinstance(message.raw_data, dict):
                reasoning_content = message.raw_data.get("reasoning_content")
            if message.is_tool_call():
                tool_calls = [
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                        "type": "function",
                    }
                    for tc in message.tool_calls
                ]
            litellm_messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": tool_calls,
                    "reasoning_content": reasoning_content,
                }
            )
        elif isinstance(message, ToolMessage):
            litellm_messages.append(
                {
                    "role": "tool",
                    "content": message.content,
                    "tool_call_id": message.id,
                }
            )
        elif isinstance(message, SystemMessage):
            litellm_messages.append({"role": "system", "content": message.content})
    return litellm_messages


def to_mlx_messages(
    messages: list[Message], tools_schema: Optional[list[dict]] = None
) -> list[dict[str, Any]]:
    """
    Convert Tau2 messages to the structure expected by the local MLX/Qwen chat template.
    """
    mlx_messages: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, UserMessage):
            mlx_messages.append({"role": "user", "content": message.content})
        elif isinstance(message, AssistantMessage):
            tool_calls = None
            reasoning_content = None
            if isinstance(message.raw_data, dict):
                reasoning_content = message.raw_data.get("reasoning_content")
            if message.is_tool_call():
                tool_calls = [
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                    for tc in message.tool_calls
                ]
            mlx_messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": tool_calls,
                    "reasoning_content": reasoning_content,
                }
            )
        elif isinstance(message, ToolMessage):
            mlx_messages.append(
                {
                    "role": "tool",
                    "content": message.content,
                    "tool_call_id": message.id,
                }
            )
        elif isinstance(message, SystemMessage):
            mlx_messages.append(
                {
                    "role": "system",
                    "content": _normalize_local_mlx_system_content(
                        message.content, tools_schema=tools_schema
                    ),
                }
            )
    return mlx_messages


def validate_message(message: Message) -> None:
    """
    Validate the message.
    """

    def has_text_content(message: Message) -> bool:
        """
        Check if the message has text content.
        """
        return message.content is not None and bool(message.content.strip())

    def has_content_or_tool_calls(message: ParticipantMessageBase) -> bool:
        """
        Check if the message has content or tool calls.
        """
        return message.has_content() or message.is_tool_call()

    if isinstance(message, SystemMessage):
        assert has_text_content(message), (
            f"System message must have content. got {message}"
        )
    if isinstance(message, ParticipantMessageBase):
        assert has_content_or_tool_calls(message), (
            f"Message must have content or tool calls. got {message}"
        )


def validate_message_history(messages: list[Message]) -> None:
    """
    Validate the message history.
    """
    for message in messages:
        validate_message(message)


def set_llm_log_dir(log_dir: Optional[Path | str]) -> None:
    """
    Set the directory where LLM debug logs should be written.

    Args:
        log_dir: Path to the directory where logs should be saved, or None to disable file logging
    """
    if isinstance(log_dir, str):
        log_dir = Path(log_dir)
    llm_log_dir.set(log_dir)


def set_llm_log_mode(mode: str) -> None:
    """
    Set the LLM debug logging mode.

    Args:
        mode: Logging mode - "all" to save every LLM call, "latest" to keep only the most recent call of each type
    """
    if mode not in ("all", "latest"):
        raise ValueError(f"Invalid LLM log mode: {mode}. Must be 'all' or 'latest'")
    llm_log_mode.set(mode)


def _format_messages_for_logging(messages: list[dict]) -> list[dict]:
    """
    Format messages for debug logging by splitting content on newlines.

    Args:
        messages: List of litellm message dictionaries

    Returns:
        Modified message list with content split into lines for readability
    """
    formatted = []
    for msg in messages:
        msg_copy = msg.copy()
        if "content" in msg_copy and isinstance(msg_copy["content"], str):
            # Split content on newlines for better readability
            content_lines = msg_copy["content"].split("\n")
            if len(content_lines) > 1:
                msg_copy["content"] = content_lines
        formatted.append(msg_copy)
    return formatted


def _write_llm_log(
    request_data: dict, response_data: dict, call_name: Optional[str] = None
) -> None:
    """
    Write LLM call log to file if a log directory is set.
    Behavior depends on the current log mode:
    - "all": Saves every LLM call
    - "latest": Only keeps the most recent call of each call_name type

    Args:
        request_data: Dictionary containing request information
        response_data: Dictionary containing response information
        call_name: Optional name identifying the purpose of this LLM call
                   (e.g., "detect_interrupt", "generate_agent_message")
    """
    log_dir = llm_log_dir.get()

    if log_dir is None:
        # No log directory set, skip logging
        return

    # Ensure log directory exists
    log_dir.mkdir(parents=True, exist_ok=True)

    # Get current logging mode
    current_log_mode = llm_log_mode.get()

    # If mode is "latest" and call_name is provided, remove existing files with the same call_name
    if current_log_mode == "latest" and call_name:
        # Find and remove existing files with this call_name
        pattern = f"*_{call_name}_*.json"
        existing_files = list(log_dir.glob(pattern))
        for existing_file in existing_files:
            try:
                existing_file.unlink()
            except FileNotFoundError:
                # File might have been removed by another thread, ignore
                pass

    # Create a new file for this LLM call
    call_id = str(uuid.uuid4())[:8]  # Use short UUID for readability
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # milliseconds

    # Include call_name in filename if provided
    if call_name:
        log_file = log_dir / f"{timestamp}_{call_name}_{call_id}.json"
    else:
        log_file = log_dir / f"{timestamp}_{call_id}.json"

    # Create complete JSON structure with both request and response
    call_data = {
        "call_id": call_id,
        "call_name": call_name,
        "timestamp": datetime.now().isoformat(),
        "request": request_data,
        "response": response_data,
    }

    # Write to file with indentation
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(call_data, f, indent=2)


def generate(
    model: str,
    messages: list[Message],
    tools: Optional[list[Tool]] = None,
    tool_choice: Optional[str] = None,
    call_name: Optional[str] = None,
    **kwargs: Any,
) -> UserMessage | AssistantMessage:
    """
    Generate a response from the model.

    Args:
        model: The model to use.
        messages: The messages to send to the model.
        tools: The tools to use.
        tool_choice: The tool choice to use.
        call_name: Optional name identifying the purpose of this LLM call
                   (e.g., "detect_interrupt", "generate_agent_message").
                   Used for logging and debugging.
        **kwargs: Additional arguments to pass to the model.

    Returns: A tuple containing the message and the cost.
    """
    validate_message_history(messages)
    if kwargs.get("num_retries") is None:
        kwargs["num_retries"] = DEFAULT_MAX_RETRIES
    local_tool_retry = bool(kwargs.pop("local_tool_retry", True))
    local_tool_retry_mode = str(
        kwargs.pop(
            "local_tool_retry_mode",
            "full" if local_tool_retry else "off",
        )
    ).strip().lower()
    if local_tool_retry_mode not in {"full", "salvage_only", "off"}:
        raise ValueError(f"Unsupported local_tool_retry_mode: {local_tool_retry_mode}")

    # Vertex AI Gemini 3 models require VERTEXAI_LOCATION="global"
    if model.startswith("vertex_ai/gemini-3") and not os.environ.get(
        "VERTEXAI_LOCATION"
    ):
        os.environ["VERTEXAI_LOCATION"] = "global"

    tools_schema = [tool.openai_schema for tool in tools] if tools else None
    local_model_path = _resolve_local_mlx_model_path(model)
    model_messages = (
        to_mlx_messages(messages, tools_schema=tools_schema)
        if local_model_path is not None
        else to_litellm_messages(messages)
    )
    if tools_schema and tool_choice is None:
        tool_choice = "auto"

    # Prepare request data for logging
    formatted_messages = _format_messages_for_logging(model_messages)
    request_data = {
        "model": model,
        "messages": formatted_messages,
        "tools": tools_schema,
        "tool_choice": tool_choice,
        "kwargs": {
            k: str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v
            for k, v in kwargs.items()
        },
    }
    request_data["kwargs"]["local_tool_retry"] = local_tool_retry
    request_data["kwargs"]["local_tool_retry_mode"] = local_tool_retry_mode
    request_timestamp = datetime.now().isoformat()

    if local_model_path is not None:
        start_time = time.perf_counter()
        try:
            message = _generate_with_mlx(
                local_model_path,
                model_messages,
                tools_schema,
                tool_choice,
                **kwargs,
            )
        except Exception as e:
            logger.error(e)
            raise e
        generation_time_seconds = time.perf_counter() - start_time
        message.generation_time_seconds = generation_time_seconds
        cost = message.cost
        usage = message.usage
        content = message.content
        tool_calls = message.tool_calls
        should_retry_tool_call = local_tool_retry_mode in {"full", "salvage_only"} and (
            _should_retry_local_tool_call(
                content,
                tool_calls,
                tools_schema,
            )
            or bool(tool_choice == "required" and tools_schema and not tool_calls)
        )
        if should_retry_tool_call and local_tool_retry_mode == "salvage_only":
            salvage_message = _salvage_local_tool_call(
                local_model_path,
                content or "",
                tools_schema,
                **kwargs,
            )
            if salvage_message is not None:
                message = salvage_message
                generation_time_seconds = time.perf_counter() - start_time
                message.generation_time_seconds = generation_time_seconds
                cost = message.cost
                usage = message.usage
                content = message.content
                tool_calls = message.tool_calls
        elif should_retry_tool_call:
            retry_messages = _append_local_tool_retry_guidance(model_messages)
            logger.info("Retrying local MLX generation with forced immediate tool call")
            try:
                retry_message = _generate_with_mlx(
                    local_model_path,
                    retry_messages,
                    tools_schema,
                    "required",
                    **kwargs,
                )
            except Exception as retry_exc:
                logger.warning(
                    f"Local MLX tool-call retry failed, keeping original response: {retry_exc}"
                )
                salvage_message = _salvage_local_tool_call(
                    local_model_path,
                    content or "",
                    tools_schema,
                    **kwargs,
                )
                if salvage_message is not None:
                    message = salvage_message
                    generation_time_seconds = time.perf_counter() - start_time
                    message.generation_time_seconds = generation_time_seconds
                    cost = message.cost
                    usage = message.usage
                    content = message.content
                    tool_calls = message.tool_calls
            else:
                if retry_message.tool_calls:
                    message = retry_message
                    message.raw_data = {
                        **(message.raw_data or {}),
                        "tool_retry_applied": True,
                    }
                    generation_time_seconds = time.perf_counter() - start_time
                    message.generation_time_seconds = generation_time_seconds
                    cost = message.cost
                    usage = message.usage
                    content = message.content
                    tool_calls = message.tool_calls
                else:
                    logger.warning(
                        "Local MLX retry still returned text instead of a tool call; keeping original response"
                    )
                    salvage_message = _salvage_local_tool_call(
                        local_model_path,
                        retry_message.content or content or "",
                        tools_schema,
                        **kwargs,
                    )
                    if salvage_message is not None:
                        message = salvage_message
                        generation_time_seconds = time.perf_counter() - start_time
                        message.generation_time_seconds = generation_time_seconds
                        cost = message.cost
                        usage = message.usage
                        content = message.content
                        tool_calls = message.tool_calls
    else:
        if completion is None:
            raise ModuleNotFoundError(
                "LiteLLM is not available and the requested model is not a local MLX path."
            )

        start_time = time.perf_counter()
        try:
            response = completion(
                model=model,
                messages=model_messages,
                tools=tools_schema,
                tool_choice=tool_choice,
                **kwargs,
            )
        except Exception as e:
            logger.error(e)
            raise e
        generation_time_seconds = time.perf_counter() - start_time
        cost = get_response_cost(response)
        usage = get_response_usage(response)

        response_choice = response.choices[0]
        try:
            finish_reason = response_choice.finish_reason
            if finish_reason == "length":
                logger.warning("Output might be incomplete due to token limit!")
        except Exception as e:
            logger.error(e)
            raise e
        assert response_choice.message.role == "assistant", (
            "The response should be an assistant message"
        )
        content = response_choice.message.content
        raw_tool_calls = response_choice.message.tool_calls or []
        tool_calls = [
            ToolCall(
                id=tool_call.id,
                name=tool_call.function.name,
                arguments=json.loads(tool_call.function.arguments),
            )
            for tool_call in raw_tool_calls
        ]
        tool_calls = tool_calls or None

        message = AssistantMessage(
            role="assistant",
            content=content,
            tool_calls=tool_calls,
            cost=cost,
            usage=usage,
            raw_data=response.to_dict(),
            generation_time_seconds=generation_time_seconds,
        )

    # Log complete LLM call (request + response)
    response_data = {
        "timestamp": datetime.now().isoformat(),
        "content": content,
        "tool_calls": [tc.model_dump() for tc in tool_calls] if tool_calls else None,
        "cost": cost,
        "usage": usage,
        "generation_time_seconds": generation_time_seconds,
    }
    # Add timestamp to request data
    request_data["timestamp"] = request_timestamp
    _write_llm_log(request_data, response_data, call_name=call_name)

    return message


def get_cost(messages: list[Message]) -> tuple[float, float] | None:
    """
    Get the cost of the interaction between the agent and the user.
    Returns None if any message has no cost.
    """
    agent_cost = 0
    user_cost = 0
    for message in messages:
        if isinstance(message, ToolMessage):
            continue
        if message.cost is not None:
            if isinstance(message, AssistantMessage):
                agent_cost += message.cost
            elif isinstance(message, UserMessage):
                user_cost += message.cost
        else:
            logger.warning(f"Message {message.role}: {message.content} has no cost")
            return None
    return agent_cost, user_cost


def get_token_usage(messages: list[Message]) -> dict:
    """
    Get the token usage of the interaction between the agent and the user.
    """
    usage = {"completion_tokens": 0, "prompt_tokens": 0}
    for message in messages:
        if isinstance(message, ToolMessage):
            continue
        if message.usage is None:
            logger.warning(f"Message {message.role}: {message.content} has no usage")
            continue
        usage["completion_tokens"] += message.usage["completion_tokens"]
        usage["prompt_tokens"] += message.usage["prompt_tokens"]
    return usage


def extract_json_from_llm_response(response: str) -> str:
    """
    Extract JSON from an LLM response, handling markdown code blocks.
    """
    # Try to extract JSON from markdown code blocks
    # Match ```json ... ``` or ``` ... ```
    pattern = r"```(?:json)?\s*([\s\S]*?)```"
    match = re.search(pattern, response)
    if match:
        return match.group(1).strip()

    # If no code block, try to find JSON object directly
    # Look for content between first { and last }
    start = response.find("{")
    end = response.rfind("}")
    if start != -1 and end != -1 and end > start:
        return response[start : end + 1]

    # Return original response as fallback
    return response
