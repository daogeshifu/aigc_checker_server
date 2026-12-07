"""Optional supervised calibration layer for risk score fusion.

默认未配置 CALIBRATION_MODEL_PATH 时保持恒等映射（calibrated=False）。
加载通过 scripts/train_calibration.py 离线拟合的校准 JSON 后，按语种将模型判别分、
统计特征及可选实测 token 概率/Binoculars 特征映射为校准后的风险分（0–100）。
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

CALIBRATION_MODEL_PATH = os.getenv("CALIBRATION_MODEL_PATH", "").strip()
_MODEL_CACHE: dict[str, Any] | None = None
_MODEL_LOADED_PATH: str | None = None


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)


def load_calibration_model(path: str | Path | None = None) -> dict[str, Any] | None:
    """加载校准模型 JSON；路径为空或不存在时返回 None（保持未校准模式）。"""
    global _MODEL_CACHE, _MODEL_LOADED_PATH
    resolved = str(path if path is not None else os.getenv("CALIBRATION_MODEL_PATH", CALIBRATION_MODEL_PATH)).strip()
    if not resolved:
        return None
    if _MODEL_LOADED_PATH == resolved and _MODEL_CACHE is not None:
        return _MODEL_CACHE
    model_path = Path(resolved)
    if not model_path.is_file():
        logger.warning("Calibration model file not found: %s (staying uncalibrated)", resolved)
        return None
    data = json.loads(model_path.read_text(encoding="utf-8"))
    if data.get("version") != "calibration_v1" or not isinstance(data.get("profiles"), dict):
        raise ValueError("Invalid calibration model format; expected version=calibration_v1")
    _MODEL_CACHE = data
    _MODEL_LOADED_PATH = resolved
    return data


def set_calibration_model(model: dict[str, Any] | None) -> None:
    """用于测试或热加载时显式覆盖内存中的校准模型。"""
    global _MODEL_CACHE, _MODEL_LOADED_PATH
    _MODEL_CACHE = model
    _MODEL_LOADED_PATH = "<in-memory>" if model is not None else None


def active_calibration_model() -> dict[str, Any] | None:
    if _MODEL_LOADED_PATH == "<in-memory>":
        return _MODEL_CACHE
    return load_calibration_model()


def calibrate_chunk_score(score: float, genre: str, features: dict) -> float:
    """块级评分保持恒等映射，避免在文档融合校准前叠加重复缩放。"""
    return score


def calibrate_document_score(score: float, genre: str, doc_features: dict) -> float:
    """保留向后兼容签名；多特征融合校准由 apply_document_calibration 在聚合与 PPL 测量后统一执行。"""
    return score


def extract_calibration_features(result: dict[str, Any], probability: dict[str, Any] | None = None) -> dict[str, float]:
    """从聚合结果、分块明细与实测概率中提取校准器所需的纯数值特征。"""
    chunks = result.get("chunks") or []
    doc_features = result.get("document_features") or {}
    total_weight = 0.0
    qwen_weight = 0.0
    qwen_sum = 0.0
    qwen_conf_sum = 0.0
    feat_sum = 0.0
    for chunk in chunks:
        weight = float(chunk.get("features", {}).get("char_count") or len(chunk.get("text", "")) or 1)
        sb = chunk.get("score_breakdown") or {}
        total_weight += weight
        feat_sum += float(sb.get("feature_score", chunk.get("ai_score", 50.0))) * weight
        if chunk.get("judge_mode") == "qwen":
            qwen_weight += weight
            qwen_sum += float(sb.get("qwen_score", chunk.get("ai_score", 50.0))) * weight
            qwen_conf_sum += float(sb.get("qwen_confidence") or chunk.get("confidence", 0.5)) * weight

    avg_feat = feat_sum / total_weight if total_weight else float(result.get("risk_score", 50.0))
    qwen_coverage = qwen_weight / total_weight if total_weight else 0.0
    avg_qwen = qwen_sum / qwen_weight if qwen_weight else avg_feat
    avg_qwen_conf = qwen_conf_sum / qwen_weight if qwen_weight else 0.38

    extracted: dict[str, float] = {
        "raw_risk_score": float(result.get("risk_score", float(result.get("ai_probability", 50.0)))),
        "qwen_score": avg_qwen,
        "qwen_confidence": avg_qwen_conf,
        "qwen_coverage": qwen_coverage,
        "feature_score": avg_feat,
        "burstiness": float(doc_features.get("burstiness", 0.0)),
        "sentence_length_std": float(doc_features.get("sentence_length_std", 0.0)),
        "lexical_diversity": float(doc_features.get("mattr") if doc_features.get("mattr") is not None
                                   else doc_features.get("lexical_diversity", 0.0)),
        "repeated_ngram_ratio": float(doc_features.get("repeated_ngram_ratio", 0.0)),
        "connector_density": float(doc_features.get("connector_density", 0.0)),
        "punctuation_density": float(doc_features.get("punctuation_density", 0.0)),
    }
    if probability and probability.get("status") == "measured":
        for key in ("nll", "nll_std", "nll_p10", "nll_p50", "nll_p90", "low_surprisal_ratio", "burstiness_nll", "binoculars_score"):
            val = probability.get(key)
            if isinstance(val, (int, float)) and math.isfinite(val):
                extracted[key] = float(val)
    return extracted


def predict_profile_score(profile: dict[str, Any], features: dict[str, float]) -> float | None:
    """用标准化逻辑回归参数计算 0–100 校准分数；特征缺失时返回 None。"""
    names = profile.get("features") or []
    means = profile.get("means") or []
    stds = profile.get("stds") or []
    weights = profile.get("weights") or []
    if not names or not (len(names) == len(means) == len(stds) == len(weights)):
        return None
    logit = float(profile.get("bias", 0.0))
    for name, mean, std, weight in zip(names, means, stds, weights):
        if name not in features:
            return None
        scale = float(std) if float(std) > 1e-9 else 1.0
        logit += float(weight) * ((float(features[name]) - float(mean)) / scale)
    temperature = max(1e-3, float(profile.get("temperature", 1.0)))
    return round(_clamp(_sigmoid(logit / temperature) * 100.0, 0.0, 100.0), 2)


def _select_profile(model: dict[str, Any], language: str, features: dict[str, float]) -> tuple[str, dict[str, Any], bool] | None:
    # 若已测量原文概率且校准模型包含 probability_profiles 且特征齐备，优先使用概率融合校准器。
    prob_profiles = model.get("probability_profiles") or {}
    for key in (language, "default"):
        profile = prob_profiles.get(key)
        if isinstance(profile, dict) and all(name in features for name in profile.get("features", [])):
            return f"probability:{key}", profile, True
    profiles = model.get("profiles") or {}
    for key in (language, "default"):
        profile = profiles.get(key)
        if isinstance(profile, dict) and all(name in features for name in profile.get("features", [])):
            return key, profile, False
    return None


def _triad_percentages(score: float) -> dict[str, int]:
    ai_strength = _clamp((score - 45) / 55, 0, 1) ** 1.2
    human_strength = _clamp((55 - score) / 55, 0, 1) ** 1.2
    mixed_strength = max(0.1, 1 - abs(score - 50) / 45)
    total = ai_strength + human_strength + mixed_strength
    rounded = {
        "ai": int(round(ai_strength / total * 100)),
        "mixed": int(round(mixed_strength / total * 100)),
        "human": int(round(human_strength / total * 100)),
    }
    diff = 100 - sum(rounded.values())
    if diff:
        rounded["mixed"] += diff
    return rounded


def apply_document_calibration(
    result: dict[str, Any],
    probability: dict[str, Any] | None = None,
    *,
    model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """当已配置有效校准模型时，对文档级分数执行有监督校准，并诚实标记语义与概率参与状态。"""
    active = model if model is not None else active_calibration_model()
    if not active:
        return result

    language = (result.get("analysis") or {}).get("language") or "default"
    features = extract_calibration_features(result, probability)
    selected = _select_profile(active, language, features)
    if not selected:
        return result

    profile_name, profile, used_probability = selected
    calibrated_score = predict_profile_score(profile, features)
    if calibrated_score is None:
        return result

    raw_score = float(result.get("risk_score", float(result.get("ai_probability", 0.0))))
    score_label = "AI Generated" if calibrated_score >= 70 else "Mixed" if calibrated_score >= 40 else "Human Written"
    low_conf = result.get("confidence") == "low"

    result["risk_score"] = calibrated_score
    result["ai_probability"] = f"{calibrated_score:.2f}"
    result["score_label"] = score_label
    result["label"] = "Insufficient Evidence" if low_conf else score_label
    result["assessment_status"] = "insufficient_evidence" if low_conf else "assessed"
    result["calibrated"] = True
    result["score_semantics"] = "calibrated_risk_score"
    if isinstance(result.get("summary"), dict):
        result["summary"]["confidence_label"] = result["label"]
        result["summary"]["percentages"] = _triad_percentages(calibrated_score)
    if used_probability and isinstance(result.get("probability"), dict) and result["probability"].get("status") == "measured":
        result["probability"]["used_in_risk_score"] = True
    result["calibration"] = {
        "version": active.get("version", "calibration_v1"),
        "profile": profile_name,
        "raw_risk_score": round(raw_score, 2),
        "used_probability": used_probability,
    }
    return result
