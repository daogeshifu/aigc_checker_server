from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np

from services.schemas import TokenProbabilityResult


def token_logprobs(logits: np.ndarray, targets: list[int]) -> np.ndarray:
    """Stable log-softmax/gather, with bounded temporary vocabulary matrices."""
    if logits.ndim != 2 or logits.shape[0] != len(targets):
        raise ValueError("Logits and target tokens must align")
    scores = []
    for offset in range(0, len(targets), 32):
        rows = np.asarray(logits[offset:offset + 32], dtype=np.float64)
        if not np.isfinite(rows).all():
            raise ValueError("Model produced nonfinite logits")
        ids = np.asarray(targets[offset:offset + len(rows)], dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= rows.shape[1]):
            raise ValueError("Target token is outside the vocabulary")
        maximum = rows.max(axis=1)
        log_normalizer = maximum + np.log(np.exp(rows - maximum[:, None]).sum(axis=1))
        scores.extend(rows[np.arange(len(rows)), ids] - log_normalizer)
    return np.minimum(np.asarray(scores, dtype=np.float64), 0.0)


def token_cross_entropy(performer_logits: np.ndarray, observer_logits: np.ndarray) -> np.ndarray:
    """Compute per-position H(P_performer, P_observer) = -sum_v P_perf(v) log P_obs(v) in bounded batches."""
    if performer_logits.ndim != 2 or performer_logits.shape != observer_logits.shape:
        raise ValueError("Observer and performer logits must have identical shape for Binoculars")
    entropies = []
    for offset in range(0, performer_logits.shape[0], 32):
        p_rows = np.asarray(performer_logits[offset:offset + 32], dtype=np.float64)
        o_rows = np.asarray(observer_logits[offset:offset + 32], dtype=np.float64)
        if not (np.isfinite(p_rows).all() and np.isfinite(o_rows).all()):
            raise ValueError("Model produced nonfinite logits during Binoculars calculation")
        p_max = p_rows.max(axis=1, keepdims=True)
        p_exp = np.exp(p_rows - p_max)
        p_probs = p_exp / p_exp.sum(axis=1, keepdims=True)
        o_max = o_rows.max(axis=1, keepdims=True)
        o_log_probs = (o_rows - o_max) - np.log(np.exp(o_rows - o_max).sum(axis=1, keepdims=True))
        entropies.extend(-(p_probs * o_log_probs).sum(axis=1))
    return np.maximum(np.asarray(entropies, dtype=np.float64), 0.0)


def _nll_burstiness(nlls: np.ndarray, block_size: int = 16) -> float:
    """局部 token 惊讶度波动（分块 NLL 变异系数），捕捉生成文本概率平滑特征。"""
    mean_nll = float(nlls.mean())
    if mean_nll <= 1e-9:
        return 0.0
    if len(nlls) >= block_size * 2:
        usable = (len(nlls) // block_size) * block_size
        blocks = nlls[:usable].reshape(-1, block_size).mean(axis=1)
        return float(blocks.std() / mean_nll)
    return float(nlls.std() / mean_nll)


class CpuScorer:
    def __init__(self, model, *, model_name: str, model_sha256: str, runtime: str,
                 context_tokens: int = 1024, stride_tokens: int = 512,
                 max_tokens: int = 16000, performer_model=None,
                 performer_model_name: str | None = None):
        if context_tokens < 4 or not 0 < stride_tokens < context_tokens:
            raise ValueError("Require context >= 4 and 0 < stride < context")
        if max_tokens < 2:
            raise ValueError("max_tokens must be at least two")
        self.model = model
        self.model_name = model_name
        self.model_sha256 = model_sha256
        self.runtime = runtime
        self.context_tokens = context_tokens
        self.stride_tokens = stride_tokens
        self.max_tokens = max_tokens
        self.performer_model = performer_model
        self.performer_model_name = performer_model_name

    @classmethod
    def from_file(cls, path: str, *, threads: int = 4, context_tokens: int = 1024,
                  stride_tokens: int = 512, max_tokens: int = 16000,
                  performer_path: str | None = None):
        # Import only in the optional service, never in the normal API process.
        import llama_cpp

        model_path = Path(path)
        with model_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        model = llama_cpp.Llama(
            model_path=str(model_path), n_gpu_layers=0, n_ctx=context_tokens,
            n_threads=threads, n_threads_batch=threads, n_batch=min(128, context_tokens),
            logits_all=True, verbose=False,
        )
        performer_model = None
        performer_name = None
        if performer_path:
            p_path = Path(performer_path)
            performer_model = llama_cpp.Llama(
                model_path=str(p_path), n_gpu_layers=0, n_ctx=context_tokens,
                n_threads=threads, n_threads_batch=threads, n_batch=min(128, context_tokens),
                logits_all=True, verbose=False,
            )
            performer_name = p_path.name
        return cls(model, model_name=model_path.name, model_sha256=digest,
                   runtime=f"llama-cpp-python/{llama_cpp.__version__}",
                   context_tokens=context_tokens, stride_tokens=stride_tokens,
                   max_tokens=max_tokens, performer_model=performer_model,
                   performer_model_name=performer_name)

    def score(self, text: str, *, include_token_logprobs: bool = False) -> dict:
        started = time.monotonic()
        # No chat template, instructions, or generated continuation are involved.
        encoded = text.encode("utf-8")
        tokens = self.model.tokenize(encoded, add_bos=True, special=False)
        if len(tokens) < 2:
            raise ValueError("Text has fewer than two tokens")
        if len(tokens) > self.max_tokens:
            raise ValueError("Text exceeds the scorer token limit; nothing was truncated")
        use_binoculars = self.performer_model is not None
        if use_binoculars:
            perf_tokens = self.performer_model.tokenize(encoded, add_bos=True, special=False)
            if perf_tokens != tokens:
                raise ValueError("Observer and performer models must share an identical tokenizer for Binoculars")

        values = []
        cross_values = []
        try:
            for target_start in range(1, len(tokens), self.stride_tokens):
                target_end = min(target_start + self.stride_tokens, len(tokens))
                context_start = max(0, target_end - self.context_tokens)
                window = tokens[context_start:target_end]
                self.model.reset()
                self.model.eval(window[:-1])
                row_start = target_start - context_start - 1
                obs_logits = self.model.scores[row_start:len(window) - 1]
                values.extend(token_logprobs(obs_logits, tokens[target_start:target_end]))
                if use_binoculars:
                    self.performer_model.reset()
                    self.performer_model.eval(window[:-1])
                    perf_logits = self.performer_model.scores[row_start:len(window) - 1]
                    cross_values.extend(token_cross_entropy(perf_logits, obs_logits))
        finally:
            self.model.reset()
            if use_binoculars:
                self.performer_model.reset()
        nlls = -np.asarray(values, dtype=np.float64)
        nll = float(nlls.mean())
        # Overflow/invalid results must be explicit failures, never capped proxies.
        perplexity = math.exp(nll)
        nll_p10, nll_p50, nll_p90 = (float(x) for x in np.percentile(nlls, [10, 50, 90]))
        low_surprisal_ratio = float((nlls < 1.0).mean())
        burstiness_nll = _nll_burstiness(nlls)
        cross_nll = None
        binoculars_score = None
        if use_binoculars and cross_values:
            cross_nll = float(np.asarray(cross_values, dtype=np.float64).mean())
            if cross_nll <= 0 or not math.isfinite(cross_nll):
                raise ValueError("Invalid non-positive cross-NLL during Binoculars calculation")
            binoculars_score = nll / cross_nll

        result = TokenProbabilityResult(
            method="causal_token_likelihood_v1", model=self.model_name,
            model_sha256=self.model_sha256, runtime=self.runtime,
            context_tokens=self.context_tokens, stride_tokens=self.stride_tokens,
            token_count=len(tokens), scored_tokens=len(values),
            first_token_policy="tokenizer_add_bos_then_skip_index_0",
            nll=nll, perplexity=perplexity, nll_std=float(nlls.std()),
            elapsed_seconds=time.monotonic() - started,
            nll_p10=nll_p10, nll_p50=nll_p50, nll_p90=nll_p90,
            low_surprisal_ratio=low_surprisal_ratio, burstiness_nll=burstiness_nll,
            cross_nll=cross_nll, binoculars_score=binoculars_score,
            performer_model=self.performer_model_name if use_binoculars else None,
        ).model_dump()
        if include_token_logprobs:
            result["token_logprobs"] = [float(value) for value in values]
        return result
