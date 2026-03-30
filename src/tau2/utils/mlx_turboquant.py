from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

import numpy as np
from loguru import logger

try:
    import mlx.core as mx
    from mlx_lm.models.base import (
        create_causal_mask,
        scaled_dot_product_attention as _ORIGINAL_SCALED_DOT_PRODUCT_ATTENTION,
    )
    from mlx_lm.models.cache import KVCache, RotatingKVCache
    import mlx_lm.models.base as mlx_base
    import mlx_lm.models.qwen3_next as qwen3_next
except ModuleNotFoundError:
    mx = None
    create_causal_mask = None
    _ORIGINAL_SCALED_DOT_PRODUCT_ATTENTION = None
    KVCache = None
    RotatingKVCache = None
    mlx_base = None
    qwen3_next = None


def _normal_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@lru_cache(maxsize=None)
def _lloyd_max_codebook(bits: int) -> np.ndarray:
    if bits <= 0:
        raise ValueError(f"bits must be positive, got {bits}")
    levels = 1 << bits
    rng = np.random.default_rng(bits)
    samples = rng.standard_normal(200_000).astype(np.float64)
    centroids = np.quantile(samples, (np.arange(levels) + 0.5) / levels)
    for _ in range(50):
        boundaries = (centroids[:-1] + centroids[1:]) / 2.0
        bins = np.digitize(samples, boundaries)
        next_centroids = centroids.copy()
        for idx in range(levels):
            mask = bins == idx
            if np.any(mask):
                next_centroids[idx] = samples[mask].mean()
        if np.max(np.abs(next_centroids - centroids)) < 1e-5:
            centroids = next_centroids
            break
        centroids = next_centroids
    return centroids.astype(np.float32)


@lru_cache(maxsize=None)
def _lloyd_max_boundaries(bits: int) -> np.ndarray:
    codebook = _lloyd_max_codebook(bits)
    return ((codebook[:-1] + codebook[1:]) / 2.0).astype(np.float32)


@lru_cache(maxsize=None)
def _orthogonal_matrix(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + dim * 17)
    matrix = rng.standard_normal((dim, dim), dtype=np.float32)
    q, _ = np.linalg.qr(matrix)
    return q.astype(np.float32)


@lru_cache(maxsize=None)
def _gaussian_projection(dim: int, sketch_dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + dim * 31 + sketch_dim * 13)
    return rng.standard_normal((dim, sketch_dim), dtype=np.float32)


@dataclass(frozen=True)
class TurboQuantSettings:
    regular_bits: int = 3
    sketch_dim: int = 64
    buffer_size: int = 128
    conversion_start: int = 1024
    seed: int = 0

    def suffix(self) -> str:
        return f"b{self.regular_bits}_m{self.sketch_dim}_buf{self.buffer_size}"


class TurboQuantKVCache:
    is_turboquant = True

    def __init__(
        self,
        *,
        settings: TurboQuantSettings,
        max_size: Optional[int] = None,
        keep: int = 0,
    ):
        if mx is None:
            raise ModuleNotFoundError("TurboQuant cache requires MLX.")

        self.settings = settings
        self.max_size = max_size
        self.keep = keep
        self.offset = 0
        self._head_dim: Optional[int] = None

        self.sink_keys = None
        self.sink_values = None
        self.comp_codes = None
        self.comp_norms = None
        self.comp_residual_norms = None
        self.comp_residual_signs = None
        self.comp_values_quant = None
        self.residual_keys = None
        self.residual_values = None

        self._rotation_np = None
        self._projection_np = None
        self._rotation_mx = None
        self._projection_mx = None
        self._codebook_np = None
        self._codebook_mx = None
        self._sqrt_dim = None

    def _init_tables(self, head_dim: int) -> None:
        if self._head_dim == head_dim:
            return
        self._head_dim = head_dim
        self._rotation_np = _orthogonal_matrix(head_dim, self.settings.seed)
        self._projection_np = _gaussian_projection(
            head_dim, self.settings.sketch_dim, self.settings.seed
        )
        self._codebook_np = _lloyd_max_codebook(self.settings.regular_bits)
        self._codebook_mx = mx.array(self._codebook_np)
        self._rotation_mx = mx.array(self._rotation_np)
        self._projection_mx = mx.array(self._projection_np)
        self._sqrt_dim = math.sqrt(float(head_dim))

    def _size_no_sink(self) -> int:
        size = 0
        if self.comp_codes is not None:
            size += int(self.comp_codes.shape[2])
        if self.residual_keys is not None:
            size += int(self.residual_keys.shape[2])
        return size

    def size(self) -> int:
        sink = 0 if self.sink_keys is None else int(self.sink_keys.shape[2])
        return sink + self._size_no_sink()

    def empty(self) -> bool:
        return self.size() == 0

    @property
    def nbytes(self) -> int:
        arrays = [
            self.sink_keys,
            self.sink_values,
            self.comp_codes,
            self.comp_norms,
            self.comp_residual_norms,
            self.comp_residual_signs,
            *(self.comp_values_quant or []),
            self.residual_keys,
            self.residual_values,
        ]
        return int(sum(a.nbytes for a in arrays if a is not None))

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(n, self.size())
        remaining = n
        if remaining <= 0:
            return 0

        if self.residual_keys is not None:
            residual_len = int(self.residual_keys.shape[2])
            drop = min(remaining, residual_len)
            if drop:
                keep = residual_len - drop
                self.residual_keys = self.residual_keys[..., :keep, :] if keep else None
                self.residual_values = self.residual_values[..., :keep, :] if keep else None
                self.offset -= drop
                remaining -= drop

        if remaining and self.comp_codes is not None:
            comp_len = int(self.comp_codes.shape[2])
            drop = min(remaining, comp_len)
            if drop:
                keep = comp_len - drop
                if keep:
                    self.comp_codes = self.comp_codes[..., :keep, :]
                    self.comp_norms = self.comp_norms[..., :keep]
                    self.comp_residual_norms = self.comp_residual_norms[..., :keep]
                    self.comp_residual_signs = self.comp_residual_signs[..., :keep, :]
                    self.comp_values_quant = [
                        value[..., :keep, :] for value in self.comp_values_quant
                    ]
                else:
                    self.comp_codes = None
                    self.comp_norms = None
                    self.comp_residual_norms = None
                    self.comp_residual_signs = None
                    self.comp_values_quant = None
                self.offset -= drop
                remaining -= drop

        if remaining and self.sink_keys is not None:
            sink_len = int(self.sink_keys.shape[2])
            drop = min(remaining, sink_len)
            if drop:
                keep = sink_len - drop
                self.sink_keys = self.sink_keys[..., :keep, :] if keep else None
                self.sink_values = self.sink_values[..., :keep, :] if keep else None
                self.offset -= drop
                remaining -= drop
        return n - remaining

    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        if create_causal_mask is None:
            return None
        if N == 1 and window_size is None and self.max_size is None:
            return None
        effective_window = window_size or self.max_size
        cache_len = self.size()
        if N == 1 and effective_window is None:
            return None
        if N == 1:
            if effective_window is None or cache_len <= effective_window:
                return None
            return mx.arange(cache_len) >= (cache_len - effective_window)
        if return_array or N > 1 or effective_window is not None:
            return create_causal_mask(
                N,
                offset=min(cache_len, effective_window or cache_len),
                window_size=effective_window,
            )
        return "causal"

    @property
    def state(self):
        return (
            self.sink_keys,
            self.sink_values,
            self.comp_codes,
            self.comp_norms,
            self.comp_residual_norms,
            self.comp_residual_signs,
            self.comp_values_quant,
            self.residual_keys,
            self.residual_values,
        )

    @state.setter
    def state(self, value):
        (
            self.sink_keys,
            self.sink_values,
            self.comp_codes,
            self.comp_norms,
            self.comp_residual_norms,
            self.comp_residual_signs,
            self.comp_values_quant,
            self.residual_keys,
            self.residual_values,
        ) = value
        inferred_dim = None
        for candidate in (
            self.sink_keys,
            self.comp_codes,
            self.residual_keys,
            self.residual_values,
        ):
            if candidate is not None:
                inferred_dim = int(candidate.shape[-1])
                break
        if inferred_dim is not None:
            self._init_tables(inferred_dim)

    @property
    def meta_state(self):
        return tuple(
            map(
                str,
                (
                    self.offset,
                    self.max_size if self.max_size is not None else -1,
                    self.keep,
                    self.settings.regular_bits,
                    self.settings.sketch_dim,
                    self.settings.buffer_size,
                    self.settings.conversion_start,
                    self.settings.seed,
                    self._head_dim if self._head_dim is not None else -1,
                ),
            )
        )

    @meta_state.setter
    def meta_state(self, value):
        (
            offset,
            max_size,
            keep,
            regular_bits,
            sketch_dim,
            buffer_size,
            conversion_start,
            seed,
            head_dim,
        ) = map(int, value)
        self.offset = offset
        self.max_size = None if max_size < 0 else max_size
        self.keep = keep
        self.settings = TurboQuantSettings(
            regular_bits=regular_bits,
            sketch_dim=sketch_dim,
            buffer_size=buffer_size,
            conversion_start=conversion_start,
            seed=seed,
        )
        if head_dim > 0:
            self._init_tables(head_dim)

    @classmethod
    def from_state(cls, state, meta_state):
        obj = cls.__new__(cls)
        obj.__init__(settings=TurboQuantSettings())
        obj.state = state
        obj.meta_state = meta_state
        return obj

    @classmethod
    def from_exact_cache(
        cls,
        cache: Any,
        *,
        settings: TurboQuantSettings,
    ) -> "TurboQuantKVCache":
        if isinstance(cache, RotatingKVCache):
            keys = cache._temporal_order(cache.keys)
            values = cache._temporal_order(cache.values)
            size = min(cache.offset, cache.max_size)
            keys = keys[..., :size, :]
            values = values[..., :size, :]
            max_size = cache.max_size
            keep = cache.keep
        elif isinstance(cache, KVCache):
            keys, values = cache.state
            size = cache.offset
            keys = keys[..., :size, :]
            values = values[..., :size, :]
            max_size = None
            keep = 0
        else:
            raise TypeError(f"Unsupported exact cache type for TurboQuant conversion: {type(cache)}")

        turbo = cls(settings=settings, max_size=max_size, keep=keep)
        if size > 0:
            turbo._append_exact(keys, values)
            turbo._enforce_layout(flush=True)
        turbo.offset = size
        return turbo

    def _append_exact(self, keys, values) -> None:
        head_dim = int(keys.shape[-1])
        self._init_tables(head_dim)
        if self.sink_keys is None and self.keep:
            take = min(self.keep, int(keys.shape[2]))
            if take:
                self.sink_keys = keys[..., :take, :]
                self.sink_values = values[..., :take, :]
            keys = keys[..., take:, :]
            values = values[..., take:, :]
        if keys.shape[2] == 0:
            return
        if self.residual_keys is None:
            self.residual_keys = keys
            self.residual_values = values
        else:
            self.residual_keys = mx.concatenate([self.residual_keys, keys], axis=2)
            self.residual_values = mx.concatenate([self.residual_values, values], axis=2)

    def _compress_tokens(self, keys, values) -> None:
        if keys is None or int(keys.shape[2]) == 0:
            return
        self._init_tables(int(keys.shape[-1]))
        keys_np = np.array(keys.astype(mx.float32))
        values_quant = mx.quantize(values.astype(mx.float32), group_size=64, bits=4)

        b, h, t, d = keys_np.shape
        flat = keys_np.reshape(-1, d)
        norms = np.linalg.norm(flat, axis=-1, keepdims=True)
        norms = np.maximum(norms, 1e-6)
        unit = flat / norms
        rotated = unit @ self._rotation_np
        scaled = rotated * self._sqrt_dim

        boundaries = _lloyd_max_boundaries(self.settings.regular_bits)
        codes = np.digitize(scaled, boundaries).astype(np.uint8)
        approx = self._codebook_np[codes]
        residual = scaled - approx
        residual_norms = np.linalg.norm(residual, axis=-1, keepdims=False).astype(np.float32)
        residual_signs = np.where(residual @ self._projection_np >= 0.0, 1, -1).astype(
            np.int8
        )

        codes_mx = mx.array(codes.reshape(b, h, t, d))
        norms_mx = mx.array(norms.reshape(b, h, t).astype(np.float32)).astype(mx.bfloat16)
        residual_norms_mx = mx.array(residual_norms.reshape(b, h, t)).astype(mx.bfloat16)
        residual_signs_mx = mx.array(
            residual_signs.reshape(b, h, t, self.settings.sketch_dim)
        )

        if self.comp_codes is None:
            self.comp_codes = codes_mx
            self.comp_norms = norms_mx
            self.comp_residual_norms = residual_norms_mx
            self.comp_residual_signs = residual_signs_mx
            self.comp_values_quant = [v for v in values_quant]
        else:
            self.comp_codes = mx.concatenate([self.comp_codes, codes_mx], axis=2)
            self.comp_norms = mx.concatenate([self.comp_norms, norms_mx], axis=2)
            self.comp_residual_norms = mx.concatenate(
                [self.comp_residual_norms, residual_norms_mx], axis=2
            )
            self.comp_residual_signs = mx.concatenate(
                [self.comp_residual_signs, residual_signs_mx], axis=2
            )
            self.comp_values_quant = [
                mx.concatenate([current, new], axis=2)
                for current, new in zip(self.comp_values_quant, values_quant)
            ]

    def _enforce_layout(self, *, flush: bool = False) -> None:
        if self.residual_keys is not None:
            residual_len = int(self.residual_keys.shape[2])
            target = 0 if flush else self.settings.buffer_size
            if residual_len > target:
                n_to_compress = residual_len - target
                keys = self.residual_keys[..., :n_to_compress, :]
                values = self.residual_values[..., :n_to_compress, :]
                self._compress_tokens(keys, values)
                if target:
                    self.residual_keys = self.residual_keys[..., n_to_compress:, :]
                    self.residual_values = self.residual_values[..., n_to_compress:, :]
                else:
                    self.residual_keys = None
                    self.residual_values = None

        if self.max_size is not None:
            sink = 0 if self.sink_keys is None else int(self.sink_keys.shape[2])
            capacity = max(self.max_size - sink, 0)
            while self._size_no_sink() > capacity and self.comp_codes is not None:
                overflow = self._size_no_sink() - capacity
                comp_len = int(self.comp_codes.shape[2])
                drop = min(overflow, comp_len)
                keep = comp_len - drop
                if keep:
                    self.comp_codes = self.comp_codes[..., drop:, :]
                    self.comp_norms = self.comp_norms[..., drop:]
                    self.comp_residual_norms = self.comp_residual_norms[..., drop:]
                    self.comp_residual_signs = self.comp_residual_signs[..., drop:, :]
                    self.comp_values_quant = [
                        value[..., drop:, :] for value in self.comp_values_quant
                    ]
                else:
                    self.comp_codes = None
                    self.comp_norms = None
                    self.comp_residual_norms = None
                    self.comp_residual_signs = None
                    self.comp_values_quant = None
            if self._size_no_sink() > capacity and self.residual_keys is not None:
                overflow = self._size_no_sink() - capacity
                residual_len = int(self.residual_keys.shape[2])
                drop = min(overflow, residual_len)
                keep = residual_len - drop
                if keep:
                    self.residual_keys = self.residual_keys[..., drop:, :]
                    self.residual_values = self.residual_values[..., drop:, :]
                else:
                    self.residual_keys = None
                    self.residual_values = None

    def update_and_fetch(self, keys, values):
        self._append_exact(keys, values)
        self.offset += int(keys.shape[2])
        self._enforce_layout(flush=False)
        return self, self

    def _approx_compressed_keys(self, head_index: int):
        if self.comp_codes is None:
            return None, None, None
        codes = self.comp_codes[:, head_index, :, :]
        approx_scaled = mx.take(self._codebook_mx, codes, axis=0)
        base = approx_scaled.astype(mx.float32) / self._sqrt_dim
        norms = self.comp_norms[:, head_index, :].astype(mx.float32)
        residual_norms = self.comp_residual_norms[:, head_index, :].astype(mx.float32)
        residual_signs = self.comp_residual_signs[:, head_index, :, :].astype(mx.float32)
        return base, norms, (residual_norms, residual_signs)

    def _approx_all_keys(self):
        parts = []
        if self.sink_keys is not None:
            parts.append(self.sink_keys.astype(mx.float32))
        if self.comp_codes is not None:
            approx_scaled = mx.take(self._codebook_mx, self.comp_codes, axis=0)
            parts.append(approx_scaled.astype(mx.float32) / self._sqrt_dim)
        if self.residual_keys is not None:
            parts.append(self.residual_keys.astype(mx.float32))
        if not parts:
            return None
        return mx.concatenate(parts, axis=2)

    def _all_values(self):
        parts = []
        if self.sink_values is not None:
            parts.append(self.sink_values.astype(mx.float32))
        if self.comp_values_quant is not None:
            parts.append(mx.dequantize(*self.comp_values_quant, group_size=64, bits=4))
        if self.residual_values is not None:
            parts.append(self.residual_values.astype(mx.float32))
        if not parts:
            return None
        return mx.concatenate(parts, axis=2)

    def attention(self, queries: Any, *, scale: float, mask: Optional[Any]):
        if self.empty():
            raise RuntimeError("TurboQuant cache is empty")
        if queries.shape[2] != 1:
            keys = self._approx_all_keys()
            values = self._all_values()
            return mx.fast.scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale=scale,
                mask=mask,
            )

        queries = queries.astype(mx.float32) * scale
        b, n_q_heads, q_len, dim = queries.shape
        n_kv_heads = int(self.comp_codes.shape[1]) if self.comp_codes is not None else (
            int(self.residual_keys.shape[1]) if self.residual_keys is not None else int(self.sink_keys.shape[1])
        )
        n_repeats = n_q_heads // n_kv_heads
        grouped_queries = queries.reshape(b, n_kv_heads, n_repeats, q_len, dim)
        residual_scale = math.sqrt(math.pi / 2.0) / (
            float(self.settings.sketch_dim) * self._sqrt_dim
        )

        head_outputs = []
        for head_index in range(n_kv_heads):
            q_sub = grouped_queries[:, head_index, :, :, :]
            score_parts = []
            value_parts = []

            if self.sink_keys is not None:
                sink_k = self.sink_keys[:, head_index, :, :].astype(mx.float32)
                sink_v = self.sink_values[:, head_index, :, :].astype(mx.float32)
                score_parts.append(mx.matmul(q_sub, mx.swapaxes(sink_k, 1, 2)))
                value_parts.append(sink_v)

            if self.comp_codes is not None:
                base, norms, (residual_norms, residual_signs) = self._approx_compressed_keys(
                    head_index
                )
                comp_scores = mx.matmul(q_sub, mx.swapaxes(base, 1, 2))
                comp_scores = comp_scores * norms[:, None, None, :]
                q_rot = mx.matmul(q_sub, self._rotation_mx)
                q_proj = mx.matmul(q_rot, self._projection_mx)
                qjl_scores = mx.matmul(q_proj, mx.swapaxes(residual_signs, 1, 2))
                qjl_scores = qjl_scores * residual_norms[:, None, None, :] * residual_scale
                score_parts.append(comp_scores + qjl_scores)
                value_parts.append(
                    tuple(value[:, head_index, :, :] for value in self.comp_values_quant)
                )

            if self.residual_keys is not None:
                residual_k = self.residual_keys[:, head_index, :, :].astype(mx.float32)
                residual_v = self.residual_values[:, head_index, :, :].astype(mx.float32)
                score_parts.append(mx.matmul(q_sub, mx.swapaxes(residual_k, 1, 2)))
                value_parts.append(residual_v)

            scores = mx.concatenate(score_parts, axis=-1)
            if mask is not None:
                if isinstance(mask, str):
                    qL, kL = scores.shape[-2:]
                    q_indices = mx.arange(kL - qL, kL)
                    k_indices = mx.arange(kL)
                    mask_array = q_indices[:, None] >= k_indices[None]
                    scores = mx.where(mask_array, scores, mx.finfo(scores.dtype).min)
                elif mask.dtype == mx.bool_:
                    scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
                else:
                    scores = scores + mask
            weights = mx.softmax(scores, axis=-1, precise=True)

            outputs = []
            start = 0
            for values_part in value_parts:
                if isinstance(values_part, tuple):
                    length = int(values_part[0].shape[1])
                    weights_part = weights[..., start : start + length]
                    outputs.append(
                        mx.quantized_matmul(
                            weights_part,
                            *values_part,
                            transpose=False,
                            group_size=64,
                            bits=4,
                        )
                    )
                else:
                    length = int(values_part.shape[1])
                    weights_part = weights[..., start : start + length]
                    outputs.append(mx.matmul(weights_part, values_part))
                start += length
            head_output = sum(outputs)
            mx.eval(head_output)
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            head_outputs.append(head_output)

        output = mx.stack(head_outputs, axis=1)
        output = output.reshape(b, n_q_heads, q_len, dim)
        mx.eval(output)
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return output


_TURBOQUANT_PATCHED = False


def apply_turboquant_attention_patch() -> None:
    global _TURBOQUANT_PATCHED
    if _TURBOQUANT_PATCHED or mlx_base is None or qwen3_next is None:
        return

    def _patched_scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache,
        scale: float,
        mask: Optional[Any],
        sinks: Optional[Any] = None,
    ):
        if getattr(cache, "is_turboquant", False):
            if sinks is not None:
                raise ValueError("TurboQuant attention does not support attention sinks.")
            return cache.attention(queries, scale=scale, mask=mask)
        return _ORIGINAL_SCALED_DOT_PRODUCT_ATTENTION(
            queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks
        )

    mlx_base.scaled_dot_product_attention = _patched_scaled_dot_product_attention
    qwen3_next.scaled_dot_product_attention = _patched_scaled_dot_product_attention
    _TURBOQUANT_PATCHED = True
    logger.info("Applied TurboQuant attention patch to MLX full-attention path")


def maybe_turboquantize_prompt_cache(
    prompt_cache: list[Any],
    settings: Optional[TurboQuantSettings],
) -> None:
    if settings is None or not prompt_cache:
        return
    apply_turboquant_attention_patch()
    for index, cache in enumerate(prompt_cache):
        if getattr(cache, "is_turboquant", False):
            continue
        offset = getattr(cache, "offset", 0)
        if offset < settings.conversion_start:
            continue
        if isinstance(cache, (KVCache, RotatingKVCache)):
            prompt_cache[index] = TurboQuantKVCache.from_exact_cache(
                cache,
                settings=settings,
            )
