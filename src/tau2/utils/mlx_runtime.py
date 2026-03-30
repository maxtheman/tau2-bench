from __future__ import annotations

import copy
import inspect
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Optional

import numpy as np
from loguru import logger

from .mlx_turboquant import (
    TurboQuantSettings,
    maybe_turboquantize_prompt_cache,
)

try:
    import mlx.core as mx
    from mlx_lm.generate import (
        GenerationResponse,
        generation_stream,
        maybe_quantize_kv_cache,
        stream_generate,
    )
    from mlx_lm.models.cache import (
        can_trim_prompt_cache,
        make_prompt_cache,
        trim_prompt_cache,
    )
    from mlx_lm.models.turboquant_cache import (
        TurboQuantKVCache as UpstreamTurboQuantKVCache,
    )
    from mlx_lm.utils import load as mlx_load
except ModuleNotFoundError:
    mx = None
    GenerationResponse = Any
    generation_stream = None
    maybe_quantize_kv_cache = None
    stream_generate = None
    can_trim_prompt_cache = None
    make_prompt_cache = None
    trim_prompt_cache = None
    UpstreamTurboQuantKVCache = None
    mlx_load = None


_MAKE_PROMPT_CACHE_SUPPORTS_TURBO = bool(
    UpstreamTurboQuantKVCache is not None
    and
    make_prompt_cache is not None
    and "turbo_kv_bits" in inspect.signature(make_prompt_cache).parameters
)


@dataclass
class PromptCacheFetchResult:
    prompt_cache: Optional[list[Any]]
    rest_tokens: list[int]
    cached_tokens: int
    source: str


@dataclass
class PromptCacheStats:
    entries: int
    bytes: int


@dataclass
class EncodedCacheEntry:
    payload: Any
    nbytes: int


class PromptCacheCodec:
    name = "identity"

    def encode(self, prompt_cache: list[Any]) -> EncodedCacheEntry:
        return EncodedCacheEntry(payload=prompt_cache, nbytes=sum(c.nbytes for c in prompt_cache))

    def decode(self, payload: Any) -> list[Any]:
        return copy.deepcopy(payload)


class UniformAffinePromptCacheCodec(PromptCacheCodec):
    def __init__(self, *, bits: int):
        if bits not in (4, 8):
            raise ValueError(f"Unsupported cache codec bits: {bits}")
        self.bits = bits
        self.name = f"uniform_int{bits}"

    def _pack_int4(self, values: np.ndarray) -> np.ndarray:
        flat = values.astype(np.uint8).reshape(-1)
        if flat.size % 2 == 1:
            flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
        packed = flat[0::2] | (flat[1::2] << 4)
        return packed

    def _unpack_int4(self, packed: np.ndarray, size: int) -> np.ndarray:
        unpacked = np.empty(packed.size * 2, dtype=np.uint8)
        unpacked[0::2] = packed & 0x0F
        unpacked[1::2] = packed >> 4
        return unpacked[:size]

    def _to_numpy_array(self, value: Any) -> tuple[np.ndarray, str]:
        dtype_name = str(getattr(value, "dtype", ""))
        if "bfloat16" in dtype_name.lower():
            return np.array(value.astype(mx.float32)), dtype_name
        return np.array(value), dtype_name or str(np.array(value).dtype)

    def _restore_array(self, array: np.ndarray, dtype_name: str) -> Any:
        if "bfloat16" in dtype_name.lower():
            return mx.array(array.astype(np.float32, copy=False)).astype(mx.bfloat16)
        return mx.array(array.astype(np.dtype(dtype_name), copy=False))

    def _encode_array(self, value: Any) -> tuple[dict[str, Any], int]:
        array, dtype_name = self._to_numpy_array(value)
        if array.dtype.kind not in {"f"}:
            array = np.ascontiguousarray(array)
            return (
                {
                    "kind": "raw_array",
                    "shape": array.shape,
                    "dtype": dtype_name,
                    "data": array,
                },
                int(array.nbytes),
            )

        working = array.astype(np.float32, copy=False)
        max_abs = float(np.max(np.abs(working))) if working.size else 0.0
        if max_abs == 0.0:
            scale = 1.0
        else:
            scale = max_abs / (127.0 if self.bits == 8 else 7.0)

        if self.bits == 8:
            quantized = np.clip(np.round(working / scale), -127, 127).astype(np.int8)
            encoded = quantized
        else:
            quantized = np.clip(np.round(working / scale), -8, 7).astype(np.int8)
            encoded = self._pack_int4((quantized.astype(np.int16) + 8).astype(np.uint8))

        return (
            {
                "kind": "quantized_array",
                "shape": array.shape,
                "dtype": dtype_name,
                "bits": self.bits,
                "scale": scale,
                "data": encoded,
                "size": int(array.size),
            },
            int(encoded.nbytes + 8),
        )

    def _encode_tree(self, value: Any) -> tuple[dict[str, Any], int]:
        if value is None:
            return {"kind": "none"}, 0
        if isinstance(value, tuple):
            items = []
            total = 0
            for item in value:
                encoded, nbytes = self._encode_tree(item)
                items.append(encoded)
                total += nbytes
            return {"kind": "tuple", "items": items}, total
        if isinstance(value, list):
            items = []
            total = 0
            for item in value:
                encoded, nbytes = self._encode_tree(item)
                items.append(encoded)
                total += nbytes
            return {"kind": "list", "items": items}, total
        if isinstance(value, (str, int, float, bool)):
            return {"kind": "scalar", "value": value}, 0
        return self._encode_array(value)

    def _decode_tree(self, payload: dict[str, Any]) -> Any:
        kind = payload["kind"]
        if kind == "none":
            return None
        if kind == "tuple":
            return tuple(self._decode_tree(item) for item in payload["items"])
        if kind == "list":
            return [self._decode_tree(item) for item in payload["items"]]
        if kind == "scalar":
            return payload["value"]
        if kind == "raw_array":
            return self._restore_array(payload["data"], payload["dtype"])
        if kind == "quantized_array":
            data = payload["data"]
            if payload["bits"] == 8:
                quantized = data.astype(np.int16)
            else:
                quantized = self._unpack_int4(data, payload["size"]).astype(np.int16) - 8
            restored = (quantized.astype(np.float32) * float(payload["scale"])).reshape(
                payload["shape"]
            )
            return self._restore_array(restored, payload["dtype"])
        raise ValueError(f"Unsupported encoded payload kind: {kind}")

    def encode(self, prompt_cache: list[Any]) -> EncodedCacheEntry:
        payload = []
        total_nbytes = 0
        for cache_item in prompt_cache:
            encoded_state, state_nbytes = self._encode_tree(cache_item.state)
            encoded_meta, meta_nbytes = self._encode_tree(cache_item.meta_state)
            payload.append(
                {
                    "cache_class": cache_item.__class__,
                    "state": encoded_state,
                    "meta_state": encoded_meta,
                }
            )
            total_nbytes += state_nbytes + meta_nbytes
        return EncodedCacheEntry(payload=payload, nbytes=total_nbytes)

    def decode(self, payload: Any) -> list[Any]:
        caches: list[Any] = []
        for cache_entry in payload:
            cache_class = cache_entry["cache_class"]
            state = self._decode_tree(cache_entry["state"])
            meta_state = self._decode_tree(cache_entry["meta_state"])
            caches.append(cache_class.from_state(state, meta_state))
        return caches


def build_prompt_cache_codec(name: Optional[str]) -> PromptCacheCodec:
    normalized = (name or "identity").strip().lower()
    if normalized == "identity":
        return PromptCacheCodec()
    if normalized == "uniform_int8":
        return UniformAffinePromptCacheCodec(bits=8)
    if normalized == "uniform_int4":
        return UniformAffinePromptCacheCodec(bits=4)
    raise ValueError(f"Unsupported prompt cache codec: {name}")


@dataclass
class MLXRuntimeResult:
    prompt_tokens: int
    prompt_tokens_processed: int
    cached_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    peak_memory_gb: float
    finish_reason: Optional[str]
    duration_seconds: float
    generated_text: str
    generated_token_ids: list[int]
    responses: list[GenerationResponse]
    cache_source: str
    cache_tokens_after_generation: int
    cache_size_bytes_after_generation: int
    prompt_cache_stats: PromptCacheStats
    request_index: int
    session_id: Optional[str]


class PromptCachePool:
    @dataclass
    class CacheEntry:
        payload: Any
        nbytes: int

    class CacheOrder:
        def __init__(self) -> None:
            self._lru = deque()

        def __len__(self) -> int:
            return len(self._lru)

        def push(self, model_key: Any, tokens: list[int]) -> None:
            self._lru.append((model_key, tuple(tokens)))

        def remove(self, model_key: Any, tokens: list[int]) -> None:
            self._lru.remove((model_key, tuple(tokens)))

        def pop(self) -> tuple[Any, tuple[int, ...]]:
            return self._lru.popleft()

    @dataclass
    class SearchResult:
        model_key: Any
        exact: Optional[list[int]]
        shorter: Optional[list[int]]
        longer: Optional[list[int]]
        common_prefix: int

    def __init__(
        self,
        max_size: int = 32,
        max_bytes: int = 1 << 63,
        codec: Optional[PromptCacheCodec] = None,
    ):
        self.max_size = max_size
        self.max_bytes = max_bytes
        self.codec = codec or PromptCacheCodec()
        self._cache: dict[Any, dict] = {}
        self._lru = self.CacheOrder()
        self._n_bytes = 0
        self._lock = Lock()

    def __len__(self) -> int:
        return len(self._lru)

    @property
    def nbytes(self) -> int:
        return self._n_bytes

    def stats(self) -> PromptCacheStats:
        with self._lock:
            return PromptCacheStats(entries=len(self), bytes=self._n_bytes)

    def _search(self, model_key: Any, tokens: list[int]) -> SearchResult:
        if model_key not in self._cache:
            return self.SearchResult(model_key, None, None, None, 0)

        current = self._cache[model_key]
        last_cache_index = -1
        index = 0

        while index < len(tokens) and tokens[index] in current:
            current = current[tokens[index]]
            if "cache" in current:
                last_cache_index = index
            index += 1

        if last_cache_index == len(tokens) - 1:
            return self.SearchResult(model_key, tokens, None, None, 0)

        shorter = None
        if last_cache_index > 0:
            shorter = tokens[: last_cache_index + 1]

        longer = None
        common_prefix = index
        if index > 0:
            best = None
            stack = [(current, [])]
            while stack:
                node, extra = stack.pop()
                if "cache" in node:
                    if best is None or len(extra) < len(best):
                        best = extra
                else:
                    for token, next_node in node.items():
                        stack.append((next_node, extra + [token]))
            if best is not None:
                longer = tokens[:index] + best

        return self.SearchResult(model_key, None, shorter, longer, common_prefix)

    def _get(self, model_key: Any, tokens: list[int]) -> CacheEntry:
        current = self._cache[model_key]
        for token in tokens:
            current = current[token]
        return current["cache"]

    def _delete(self, model_key: Any, tokens: tuple[int, ...]) -> None:
        path = [self._cache[model_key]]
        for token in tokens:
            path.append(path[-1][token])
        cache_bytes = path[-1]["cache"].nbytes
        self._n_bytes -= cache_bytes
        del path[-1]["cache"]
        for i in reversed(range(len(tokens))):
            previous, current, token = path[i], path[i + 1], tokens[i]
            if len(current) > 0:
                break
            del previous[token]

    def fetch_nearest_cache(self, model_key: Any, tokens: list[int]) -> PromptCacheFetchResult:
        if can_trim_prompt_cache is None or trim_prompt_cache is None:
            return PromptCacheFetchResult(
                prompt_cache=None,
                rest_tokens=tokens,
                cached_tokens=0,
                source="unavailable",
            )

        with self._lock:
            result = self._search(model_key, tokens)
            if result.exact is not None:
                cache_entry = self._get(result.model_key, result.exact)
                return PromptCacheFetchResult(
                    prompt_cache=self.codec.decode(cache_entry.payload),
                    rest_tokens=[],
                    cached_tokens=len(tokens),
                    source="exact",
                )

            short_length = len(result.shorter) if result.shorter is not None else 0
            if result.longer is not None and result.common_prefix > short_length:
                cache_entry = self._get(result.model_key, result.longer)
                cache = self.codec.decode(cache_entry.payload)
                if can_trim_prompt_cache(cache):
                    prefix = min(len(tokens) - 1, result.common_prefix)
                    num_to_trim = len(result.longer) - prefix
                    trim_prompt_cache(cache, num_to_trim)
                    return PromptCacheFetchResult(
                        prompt_cache=cache,
                        rest_tokens=tokens[prefix:],
                        cached_tokens=prefix,
                        source="trimmed_longer",
                    )

            if short_length > 0:
                cache_entry = self._get(result.model_key, result.shorter)
                return PromptCacheFetchResult(
                    prompt_cache=self.codec.decode(cache_entry.payload),
                    rest_tokens=tokens[short_length:],
                    cached_tokens=short_length,
                    source="shorter_prefix",
                )

        return PromptCacheFetchResult(
            prompt_cache=None,
            rest_tokens=tokens,
            cached_tokens=0,
            source="miss",
        )

    def insert_cache(self, model_key: Any, tokens: list[int], prompt_cache: list[Any]) -> None:
        if not tokens:
            return

        is_trimmable = bool(can_trim_prompt_cache and can_trim_prompt_cache(prompt_cache))
        encoded_entry = self.codec.encode(prompt_cache)

        with self._lock:
            if model_key not in self._cache:
                self._cache[model_key] = {}
            current = self._cache[model_key]
            for index, token in enumerate(tokens):
                if token not in current:
                    current[token] = {}
                if is_trimmable and "cache" in current:
                    self._n_bytes -= current["cache"].nbytes
                    del current["cache"]
                    self._lru.remove(model_key, tokens[:index])
                current = current[token]

            if "cache" in current:
                self._lru.remove(model_key, tokens)
            else:
                current["cache"] = self.CacheEntry(
                    payload=encoded_entry.payload,
                    nbytes=encoded_entry.nbytes,
                )
                self._n_bytes += encoded_entry.nbytes

            self._lru.push(model_key, tokens)
            while len(self._lru) > self.max_size:
                stale_model_key, stale_tokens = self._lru.pop()
                self._delete(stale_model_key, stale_tokens)
            while self._n_bytes > self.max_bytes and len(self._lru) > 1:
                stale_model_key, stale_tokens = self._lru.pop()
                self._delete(stale_model_key, stale_tokens)

    def trim_to(self, *, n_sequences: Optional[int] = None, n_bytes: Optional[int] = None) -> None:
        n_sequences = max(0, n_sequences) if n_sequences is not None else 1 << 63
        n_bytes = max(0, n_bytes) if n_bytes is not None else 1 << 63
        with self._lock:
            while len(self._lru) > n_sequences:
                stale_model_key, stale_tokens = self._lru.pop()
                self._delete(stale_model_key, stale_tokens)
            while self._n_bytes > n_bytes and len(self._lru) > 1:
                stale_model_key, stale_tokens = self._lru.pop()
                self._delete(stale_model_key, stale_tokens)


class LocalMLXRuntime:
    def __init__(
        self,
        model_path: str,
        *,
        prompt_cache_size: int = 32,
        prompt_cache_bytes: Optional[int] = None,
        prompt_cache_codec: str = "identity",
    ):
        if mlx_load is None or stream_generate is None or make_prompt_cache is None:
            raise ModuleNotFoundError(
                "Direct MLX runtime requested, but mlx_lm is not installed in this environment."
            )

        self.model_path = str(Path(model_path).expanduser().resolve())
        logger.info(f"Loading local MLX runtime model from {self.model_path}")
        self.model, self.tokenizer = mlx_load(
            self.model_path,
            tokenizer_config={"trust_remote_code": True},
        )
        self.prompt_cache_codec = build_prompt_cache_codec(prompt_cache_codec)
        self.prompt_cache_pool = PromptCachePool(
            max_size=prompt_cache_size,
            max_bytes=prompt_cache_bytes if prompt_cache_bytes is not None else 1 << 63,
            codec=self.prompt_cache_codec,
        )
        self._generate_lock = Lock()
        self._session_lock = Lock()
        self._session_request_counts: dict[str, int] = {}

    def _make_runtime_prompt_cache(
        self,
        *,
        max_kv_size: Optional[int],
        turbo_kv_bits: Optional[int],
        turbo_fp16_layers: int,
    ) -> list[Any]:
        if _MAKE_PROMPT_CACHE_SUPPORTS_TURBO:
            return make_prompt_cache(
                self.model,
                max_kv_size=max_kv_size,
                turbo_kv_bits=turbo_kv_bits,
                turbo_fp16_layers=turbo_fp16_layers,
            )
        return make_prompt_cache(self.model, max_kv_size=max_kv_size)

    def _next_request_index(self, session_id: Optional[str]) -> int:
        if session_id is None:
            return 1
        with self._session_lock:
            next_index = self._session_request_counts.get(session_id, 0) + 1
            self._session_request_counts[session_id] = next_index
            return next_index

    def _prefill_prompt_prefix(
        self,
        *,
        prompt_tokens: list[int],
        prompt_cache: list[Any],
        prefill_step_size: int,
        kv_bits: Optional[int],
        kv_group_size: int,
        quantized_kv_start: int,
        prompt_progress_callback: Optional[Any],
    ) -> list[int]:
        if len(prompt_tokens) <= 1:
            return prompt_tokens

        prompt_progress_callback = prompt_progress_callback or (lambda *_: None)
        total_prompt_tokens = len(prompt_tokens)
        prompt_processed_tokens = 0
        remaining_tokens = list(prompt_tokens)

        with mx.stream(generation_stream):
            prompt_progress_callback(prompt_processed_tokens, total_prompt_tokens)
            while len(remaining_tokens) > 1:
                n_to_process = min(prefill_step_size, len(remaining_tokens) - 1)
                chunk = mx.array(remaining_tokens[:n_to_process])
                self.model(chunk[None], cache=prompt_cache)
                if maybe_quantize_kv_cache is not None:
                    maybe_quantize_kv_cache(
                        prompt_cache,
                        quantized_kv_start=quantized_kv_start,
                        kv_group_size=kv_group_size,
                        kv_bits=kv_bits,
                    )
                mx.eval([cache_item.state for cache_item in prompt_cache])
                prompt_processed_tokens += n_to_process
                prompt_progress_callback(prompt_processed_tokens, total_prompt_tokens)
                remaining_tokens = remaining_tokens[n_to_process:]
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()

        return remaining_tokens

    def generate_chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools_schema: Optional[list[dict]],
        chat_template_kwargs: Optional[dict[str, Any]] = None,
        max_tokens: int = 256,
        max_kv_size: Optional[int] = None,
        prefill_step_size: int = 512,
        kv_bits: Optional[int] = None,
        kv_group_size: int = 64,
        quantized_kv_start: int = 0,
        prompt_progress_callback: Optional[Any] = None,
        sampler: Optional[Any] = None,
        logits_processors: Optional[Any] = None,
        session_id: Optional[str] = None,
        turbo_kv_bits: Optional[int] = None,
        turbo_fp16_layers: int = 1,
        turboquant_settings: Optional[TurboQuantSettings] = None,
    ) -> MLXRuntimeResult:
        if mx is None:
            raise ModuleNotFoundError(
                "Direct MLX runtime requested, but mlx is not installed in this environment."
            )

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=tools_schema,
            add_generation_prompt=True,
            tokenize=True,
            **(chat_template_kwargs or {}),
        )
        prompt_tokens = list(prompt)
        model_key = (
            self.model_path,
            max_kv_size,
            kv_bits,
            kv_group_size,
            quantized_kv_start,
            turbo_kv_bits,
            turbo_fp16_layers,
        )
        fetch = self.prompt_cache_pool.fetch_nearest_cache(model_key, prompt_tokens)
        prompt_cache = fetch.prompt_cache
        rest_tokens = fetch.rest_tokens
        cached_tokens = fetch.cached_tokens
        cache_source = fetch.source
        use_upstream_turbo = bool(
            turbo_kv_bits is not None and _MAKE_PROMPT_CACHE_SUPPORTS_TURBO
        )

        if prompt_cache is None:
            prompt_cache = self._make_runtime_prompt_cache(
                max_kv_size=max_kv_size,
                turbo_kv_bits=turbo_kv_bits,
                turbo_fp16_layers=turbo_fp16_layers,
            )

        if len(rest_tokens) == 0 and prompt_tokens:
            if can_trim_prompt_cache(prompt_cache):
                trim_prompt_cache(prompt_cache, 1)
                rest_tokens = prompt_tokens[-1:]
                cached_tokens = max(cached_tokens - 1, 0)
                cache_source = "exact_minus_one"
            else:
                prompt_cache = self._make_runtime_prompt_cache(
                    max_kv_size=max_kv_size,
                    turbo_kv_bits=turbo_kv_bits,
                    turbo_fp16_layers=turbo_fp16_layers,
                )
                rest_tokens = prompt_tokens
                cached_tokens = 0
                cache_source = "exact_rebuilt"

        prompt_tokens_processed = len(rest_tokens)
        request_index = self._next_request_index(session_id)
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()

        generated_text = ""
        generated_token_ids: list[int] = []
        responses: list[GenerationResponse] = []
        start_time = time.perf_counter()
        first_response_time: Optional[float] = None
        with self._generate_lock:
            if len(rest_tokens) > 1:
                rest_tokens = self._prefill_prompt_prefix(
                    prompt_tokens=rest_tokens,
                    prompt_cache=prompt_cache,
                    prefill_step_size=prefill_step_size,
                    kv_bits=kv_bits,
                    kv_group_size=kv_group_size,
                    quantized_kv_start=quantized_kv_start,
                    prompt_progress_callback=prompt_progress_callback,
                )
                checkpoint_prefix_len = len(prompt_tokens) - len(rest_tokens)
                if checkpoint_prefix_len > 0:
                    checkpoint_tokens = prompt_tokens[:checkpoint_prefix_len]
                    self.prompt_cache_pool.insert_cache(
                        model_key,
                        checkpoint_tokens,
                        copy.deepcopy(prompt_cache),
                    )
            if not use_upstream_turbo:
                maybe_turboquantize_prompt_cache(prompt_cache, turboquant_settings)
            for response in stream_generate(
                self.model,
                self.tokenizer,
                rest_tokens,
                max_tokens=max_tokens,
                prompt_cache=prompt_cache,
                max_kv_size=max_kv_size,
                prefill_step_size=prefill_step_size,
                kv_bits=kv_bits,
                kv_group_size=kv_group_size,
                quantized_kv_start=quantized_kv_start,
                prompt_progress_callback=prompt_progress_callback,
                sampler=sampler,
                logits_processors=logits_processors,
            ):
                if first_response_time is None:
                    first_response_time = time.perf_counter()
                generated_text += response.text
                generated_token_ids.append(int(response.token))
                responses.append(response)

            if hasattr(mx, "synchronize"):
                mx.synchronize()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            if hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        duration_seconds = time.perf_counter() - start_time

        if not responses:
            raise RuntimeError("MLX generation produced no response")

        final_response = responses[-1]
        cache_key = prompt_tokens + generated_token_ids
        self.prompt_cache_pool.insert_cache(model_key, cache_key, prompt_cache)
        prompt_cache_stats = self.prompt_cache_pool.stats()
        prompt_time_seconds = max((first_response_time or start_time) - start_time, 0.0)
        generation_only_seconds = max(duration_seconds - prompt_time_seconds, 0.0)
        prompt_tps = (
            prompt_tokens_processed / prompt_time_seconds if prompt_time_seconds > 0 else None
        )
        generation_tps = (
            int(final_response.generation_tokens) / generation_only_seconds
            if generation_only_seconds > 0
            else float(final_response.generation_tps)
        )

        return MLXRuntimeResult(
            prompt_tokens=len(prompt_tokens),
            prompt_tokens_processed=prompt_tokens_processed,
            cached_tokens=cached_tokens,
            generation_tokens=int(final_response.generation_tokens),
            prompt_tps=float(prompt_tps) if prompt_tps is not None else 0.0,
            generation_tps=float(generation_tps),
            peak_memory_gb=float(final_response.peak_memory),
            finish_reason=final_response.finish_reason,
            duration_seconds=duration_seconds,
            generated_text=generated_text,
            generated_token_ids=generated_token_ids,
            responses=responses,
            cache_source=cache_source,
            cache_tokens_after_generation=len(cache_key),
            cache_size_bytes_after_generation=sum(cache_item.nbytes for cache_item in prompt_cache),
            prompt_cache_stats=prompt_cache_stats,
            request_index=request_index,
            session_id=session_id,
        )


_LOCAL_MLX_RUNTIME_CACHE: dict[tuple[str, int, Optional[int]], LocalMLXRuntime] = {}
_LOCAL_MLX_RUNTIME_CACHE_LOCK = Lock()


def local_mlx_turboquant_backend() -> str:
    return "mlx_lm_upstream" if _MAKE_PROMPT_CACHE_SUPPORTS_TURBO else "tau2_prototype"


def get_local_mlx_runtime(
    model_path: str,
    *,
    prompt_cache_size: int = 32,
    prompt_cache_bytes: Optional[int] = None,
    prompt_cache_codec: str = "identity",
) -> LocalMLXRuntime:
    resolved_model_path = str(Path(model_path).expanduser().resolve())
    cache_key = (
        resolved_model_path,
        prompt_cache_size,
        prompt_cache_bytes,
        prompt_cache_codec,
    )
    with _LOCAL_MLX_RUNTIME_CACHE_LOCK:
        runtime = _LOCAL_MLX_RUNTIME_CACHE.get(cache_key)
        if runtime is not None:
            return runtime
        runtime = LocalMLXRuntime(
            resolved_model_path,
            prompt_cache_size=prompt_cache_size,
            prompt_cache_bytes=prompt_cache_bytes,
            prompt_cache_codec=prompt_cache_codec,
        )
        _LOCAL_MLX_RUNTIME_CACHE[cache_key] = runtime
        return runtime
