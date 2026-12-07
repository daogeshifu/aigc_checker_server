from __future__ import annotations

import os
import re

from services.calibration import calibrate_chunk_score, calibrate_document_score


QWEN_SCORE_WEIGHT = float(os.getenv("QWEN_SCORE_WEIGHT", "0.70"))
if not 0 <= QWEN_SCORE_WEIGHT <= 1:
    raise ValueError("QWEN_SCORE_WEIGHT must be between 0 and 1")
DETECTOR_DISAGREEMENT_THRESHOLD = float(os.getenv("DETECTOR_DISAGREEMENT_THRESHOLD", "45"))


def _clamp(value: float, low: float, high: float) -> float:
    """将 value 限定在 [low, high] 区间内。"""
    return max(low, min(high, value))


def _map_label(score: float) -> str:
    """AI 风格风险分 → 可读标签：>= 70 AI Generated，>= 40 Mixed，其余 Human Written。"""
    if score >= 70:
        return "AI Generated"
    if score >= 40:
        return "Mixed"
    return "Human Written"


def _confidence_label(confidence: float) -> str:
    """将 0-1 置信度数值转换为 high/medium/low 三级标签。"""
    if confidence >= 0.72:
        return "high"
    if confidence >= 0.45:
        return "medium"
    return "low"


def _infer_feature_language(features: dict) -> str:
    language = features.get("language")
    if language in {"en", "zh", "mixed"}:
        return language
    # 兼容不含 language 字段的历史评测 JSONL：英文通常标点密度更低且句长字符数更高。
    if features.get("punctuation_density", 0.0) < 0.055 and features.get("sentence_length_std", 0.0) > 20:
        return "en"
    return "zh"


def _feature_score(features: dict) -> float:
    """基于语言感知统计特征计算 AI 风格风险分（0-100）。

    针对中英文句长标尺、连接词密度、标点密度与词汇多样性分别归一化，
    避免旧版硬编码阈值把 AI 分数压缩在 15–40 区间而引发量纲错配。
    """
    language = _infer_feature_language(features)
    burstiness = features.get("burstiness", 0.0)
    sentence_std = features.get("sentence_length_std", 0.0)
    # 优先使用长度无关的滑动窗口词汇多样性 MATTR；兼容无 mattr 字段的历史特征。
    lexical = features.get("mattr") if features.get("mattr") is not None else features.get("lexical_diversity", 0.0)
    repeated = features.get("repeated_ngram_ratio", 0.0)
    connectors = features.get("connector_density", 0.0)
    punctuation = features.get("punctuation_density", 0.0)
    paragraph_var = features.get("paragraph_length_variance", 0.0)

    if language == "en":
        uniformity = _clamp((1 - burstiness / 0.50) * 0.6 + (1 - sentence_std / 60.0) * 0.4, 0, 1)
        lexical_signal = _clamp((0.78 - lexical) / 0.30, 0, 1)
        repeat_signal = _clamp(repeated / 0.05, 0, 1)
        connector_signal = _clamp(connectors / 0.015, 0, 1)
        punctuation_signal = _clamp((0.048 - punctuation) / 0.036, 0, 1)
        paragraph_signal = _clamp(1 - paragraph_var / 6000.0, 0, 1)
        weights = (0.26, 0.22, 0.22, 0.10, 0.12, 0.08)
    else:
        uniformity = _clamp((1 - burstiness / 0.55) * 0.55 + (1 - sentence_std / 24.0) * 0.45, 0, 1)
        lexical_signal = _clamp((0.80 - lexical) / 0.34, 0, 1)
        repeat_signal = _clamp(repeated / 0.12, 0, 1)
        connector_signal = _clamp(connectors / 0.025, 0, 1)
        punctuation_signal = _clamp((0.125 - punctuation) / 0.075, 0, 1)
        paragraph_signal = _clamp(1 - paragraph_var / 2500.0, 0, 1)
        # 中文短文/问答中词汇多样性与 4-gram 重复区分度显著高于句长波动。
        weights = (0.14, 0.28, 0.30, 0.10, 0.12, 0.06)

    # One sentence/paragraph cannot establish uniformity: use a neutral signal.
    if features.get("sentence_count", 0) < 2:
        uniformity = 0.5
    if features.get("paragraph_count", 0) < 2:
        paragraph_signal = 0.5

    signals = (uniformity, repeat_signal, lexical_signal, connector_signal, punctuation_signal, paragraph_signal)
    return 100.0 * sum(w * s for w, s in zip(weights, signals)) / sum(weights)


def _style_score(qwen_result: dict) -> float:
    """从 Qwen 模型的 signals 中提取风格维度的 AI 风格风险分（0-100）。

    over_smooth 和 template_pattern 权重最高，是 AI 生成文本的主要风格特征。
    """
    signals = qwen_result.get("signals", {})
    return 100 * (
        0.35 * signals.get("over_smooth", 0.0)
        + 0.30 * signals.get("template_pattern", 0.0)
        + 0.20 * signals.get("sentence_uniformity", 0.0)
        + 0.15 * (1 - signals.get("human_detail", 0.0))
    )


def _triad_percentages(score: float) -> dict:
    """将 AI 风格风险分转换为 ai/mixed/human 三方百分比，确保合计为 100。

    使用幂次缩放让高低端分数区间的分布更有区分度，mixed 项吸收四舍五入误差。
    """
    ai_strength = _clamp((score - 45) / 55, 0, 1) ** 1.2
    human_strength = _clamp((55 - score) / 55, 0, 1) ** 1.2
    mixed_strength = max(0.1, 1 - abs(score - 50) / 45)
    total = ai_strength + human_strength + mixed_strength
    raw = {
        "ai": ai_strength / total * 100,
        "mixed": mixed_strength / total * 100,
        "human": human_strength / total * 100,
    }
    rounded = {key: int(round(value)) for key, value in raw.items()}
    diff = 100 - sum(rounded.values())
    if diff:
        rounded["mixed"] += diff
    return rounded


def score_chunk(features: dict, qwen_result: dict, genre: str, *, qwen_weight: float = QWEN_SCORE_WEIGHT) -> dict:
    """Fuse the judge and statistics, or use statistics alone on fallback.

    The configured weight and genre adjustments produce an uncalibrated risk score.
    Style signals are explanatory only; detail counts never establish authorship.
    """
    feature_score = _feature_score(features)
    style_score = _style_score(qwen_result)
    qwen_score = float(qwen_result.get("ai_score", 0.0))

    judge_mode = qwen_result.get("judge_mode", "qwen") if qwen_weight else "heuristic_skip"
    heuristic = judge_mode != "qwen"
    # Style signals come from the same judge: expose for explanation, not a third vote.
    final_score = feature_score if heuristic else qwen_weight * qwen_score + (1 - qwen_weight) * feature_score
    confidence_scale = 1.0

    # 文体惩罚/奖励：正式文体倾向降分（保守），营销文体略微加分
    if genre in {"business_doc", "academic"}:
        final_score -= 8
    elif genre == "list_or_table":
        final_score -= 15
    elif genre == "translation_like":
        final_score -= 6
    elif genre == "marketing":
        final_score += 3

    # 短文本（< 120 字符）特征不稳定，将分数向 50 中心收缩并降低置信度
    if features.get("char_count", 0) < 120:
        final_score = 50 + (final_score - 50) * 0.7
        confidence_scale *= 0.72

    # 单句文本信息量不足，置信度额外下调
    if features.get("sentence_count", 0) <= 1:
        confidence_scale *= 0.85

    final_score = _clamp(calibrate_chunk_score(final_score, genre, features), 0, 100)
    disagreement = abs(qwen_score - feature_score)
    raw_confidence = float(qwen_result.get("confidence", 0.0))
    confidence = min(raw_confidence, 0.38 if heuristic else 1.0) * confidence_scale
    warnings = []
    # 仅当模型分与特征分呈现明显跨方向/超阈冲突时才判定分歧；避免温和特征分压制高置信度模型判断。
    opposed_directions = (qwen_score >= 65 and feature_score <= 30) or (qwen_score <= 30 and feature_score >= 65)
    severe_disagreement = disagreement >= DETECTOR_DISAGREEMENT_THRESHOLD and (opposed_directions or raw_confidence < 0.85)
    if heuristic:
        warnings.append(judge_mode)
    elif qwen_weight < 1 and severe_disagreement:
        confidence = min(confidence, 0.44)
        warnings.append("detector_disagreement")
    if features.get("char_count", 0) < 120:
        confidence = min(confidence, 0.44)
        warnings.append("short_text")
    confidence = _clamp(confidence, 0, 1)

    return {
        "ai_score": round(final_score, 2),
        "label": _map_label(final_score),
        "confidence": round(confidence, 4),
        "warnings": warnings,
        "score_breakdown": {
            "feature_score": round(feature_score, 2),
            "qwen_score": qwen_score,
            "qwen_confidence": None if heuristic else raw_confidence,
            "style_score": None if heuristic else round(style_score, 2),
            "style_used_in_score": False,
        },
    }


def document_assessment(chunks: list[dict], genre: str, doc_features: dict) -> tuple[float, str, list[str]]:
    """Aggregate risk and evidence by scored, non-whitespace character counts."""
    if not chunks:
        raise ValueError("Cannot aggregate empty text")
    total_chars = max(doc_features.get("char_count", 0), 1)
    weights = []
    for chunk in chunks:
        count = chunk.get("features", {}).get("char_count")
        weights.append(count if count is not None else len(re.sub(r"\s+", "", chunk["text"])))
    total_weight = sum(weights)
    if not total_weight:
        raise ValueError("Cannot aggregate empty chunks")
    weighted_score = sum(c["ai_score"] * w for c, w in zip(chunks, weights)) / total_weight
    avg_confidence = sum(c.get("confidence", 0.0) * w for c, w in zip(chunks, weights)) / total_weight
    heuristic_weight = sum(w for c, w in zip(chunks, weights) if c.get("judge_mode") != "qwen")
    disagreement_weight = sum(w for c, w in zip(chunks, weights) if "detector_disagreement" in c.get("warnings", []))
    warnings = sorted({warning for chunk in chunks for warning in chunk.get("warnings", [])})
    if heuristic_weight:
        warnings.append("partial_heuristic" if heuristic_weight < total_weight else "statistics_only")
    # 避免长文档中极少数噪音分块的分歧把整篇文档压成证据不足；冲突字符占比达到 30% 时触发文档级降级。
    if heuristic_weight / total_weight >= 0.5 or disagreement_weight / total_weight >= 0.30 or total_chars < 120:
        avg_confidence = min(avg_confidence, 0.44)
    return _clamp(calibrate_document_score(weighted_score, genre, doc_features), 0, 100), _confidence_label(avg_confidence), warnings


def aggregate_document(chunks: list[dict], genre: str, doc_features: dict) -> dict:
    document_score, confidence, warnings = document_assessment(chunks, genre, doc_features)
    label = _map_label(document_score)
    # 高风险分块：ai_score >= 65 的分块 ID 列表，用于指导改写优先级
    high_risk_chunks = [chunk["chunk_id"] for chunk in chunks if chunk.get("ai_score", 0) >= 65]

    # These algorithms are not implemented. Never fabricate proxy measurements.
    # PPL/NLL can be populated by the optional document scorer in checker.py.
    metrics = {"perplexity": None, "nll": None, "burstiness": doc_features.get("burstiness"), "binoculars": None}

    # Chunk-level visualization; the legacy sentences key is explicitly deprecated.
    sentences = [
        {
            "chunk_id": chunk["chunk_id"],
            "granularity": "chunk",
            "text": chunk["text"],
            "ai_probability": int(round(chunk["ai_score"])),
            "confidence_level": _confidence_label(chunk["confidence"]),
            "judge_mode": chunk["judge_mode"],
            "level": max(1, min(10, int(round(chunk["ai_score"] / 10)))),
        }
        for chunk in chunks
    ]

    ai_probability = f"{document_score:.2f}"

    return {
        "label": "Insufficient Evidence" if confidence == "low" else label,
        "score_label": label,
        "assessment_status": "insufficient_evidence" if confidence == "low" else "assessed",
        "risk_score": round(document_score, 2),
        "score_semantics": "uncalibrated_risk_score",
        "calibrated": False,
        "warnings": warnings,
        "ai_probability": ai_probability,
        "confidence": confidence,
        "document_features": doc_features,
        "chunks": chunks,
        "analysis": {
            "high_risk_chunks": high_risk_chunks,
            "genre": genre,
            "language": doc_features.get("language"),
        },
        "summary": {
            "confidence_label": "Insufficient Evidence" if confidence == "low" else label,
            "percentages_semantics": "heuristic_display_weights_not_content_proportions",
            "percentages": _triad_percentages(document_score),
        },
        "metrics": metrics,
        "segments": sentences,
        "sentences": sentences,  # Deprecated alias: these are chunks, not sentence predictions.
        "granularity": "chunk",
        "vocab": {
            "semantics": "repeated_terms_not_authorship_evidence",
            "count": len(doc_features.get("suspicious_terms", [])[:10]),
            "words": doc_features.get("suspicious_terms", [])[:10],
        },
    }
