"""Offline supervised calibration trainer (zero third-party ML dependencies).

Usage:
    python3 -m scripts.train_calibration docs/benchmarks/hc3-fusion.jsonl.gz \
        --output data/calibration_model.json

Fits per-language (en/zh/default) L2-regularized logistic calibration profiles
STRICTLY on train/calibration splits (never touching the test split), validates
zero group_id leakage across splits, and prints unbiased before/after evaluation
metrics on the held-out test split.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

from scripts.evaluate_detection import summarize, validate_rows
from services.aggregate import _feature_score, document_assessment, score_chunk
from services.calibration import (
    _sigmoid,
    apply_document_calibration,
    extract_calibration_features,
    predict_profile_score,
)


BASE_FEATURE_NAMES = [
    "qwen_score",
    "feature_score",
    "lexical_diversity",
    "repeated_ngram_ratio",
    "burstiness",
    "punctuation_density",
    "connector_density",
]

PROBABILITY_EXTRA_FEATURES = [
    "nll",
    "nll_std",
    "low_surprisal_ratio",
    "burstiness_nll",
]

BINOCULARS_EXTRA_FEATURES = [
    "binoculars_score",
]


def _normalize_row_prediction(row: dict[str, Any]) -> dict[str, Any]:
    """确保每条样本具备完整的 chunks/document_features/risk_score 结构（兼容 hc3-fusion 格式）。"""
    saved = row["prediction"]
    genre = (saved.get("analysis") or {}).get("genre", "general")
    doc_features = saved.get("document_features") or {}
    chunks = []
    for index, chunk in enumerate(saved.get("chunks") or []):
        features = dict(chunk.get("features") or {})
        if "language" not in features and row.get("language"):
            features["language"] = row["language"]
        mode = chunk.get("judge_mode", "qwen")
        sb = chunk.get("score_breakdown") or {}
        if mode == "qwen":
            judge = {
                "judge_mode": "qwen",
                "ai_score": float(sb.get("qwen_score", chunk.get("ai_score", 50.0))),
                "confidence": float(sb.get("qwen_confidence", chunk.get("confidence", 0.8))),
            }
        else:
            judge = {"judge_mode": mode, "confidence": 0.38}
        scored = score_chunk(features, judge, genre)
        chunks.append({**chunk, "chunk_id": chunk.get("chunk_id", index), **scored, "features": features, "judge_mode": mode})

    if chunks:
        score, conf, warnings = document_assessment(chunks, genre, doc_features)
        base_pred = {
            **saved,
            "chunks": chunks,
            "risk_score": round(score, 2),
            "ai_probability": f"{score:.2f}",
            "confidence": conf,
            "assessment_status": "insufficient_evidence" if conf == "low" else "assessed",
            "warnings": warnings,
            "analysis": {**(saved.get("analysis") or {}), "genre": genre, "language": row.get("language", "default")},
            "document_features": doc_features,
        }
    else:
        base_pred = saved
    return {**row, "prediction": base_pred}


def _standardize(matrix: list[list[float]]) -> tuple[list[float], list[float], list[list[float]]]:
    n = len(matrix)
    d = len(matrix[0])
    means = [sum(row[j] for row in matrix) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in matrix) / n
        std = math.sqrt(var)
        stds.append(std if std > 1e-6 else 1.0)
    norm = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in matrix]
    return means, stds, norm


def fit_logistic_profile(
    samples: list[tuple[dict[str, float], int]],
    feature_names: list[str],
    *,
    l2: float = 1.5,
    steps: int = 800,
    lr: float = 0.15,
) -> dict[str, Any] | None:
    """使用纯标准库 L2 正则化逻辑回归拟合标准化校准参数。"""
    usable = [(feats, y) for feats, y in samples if all(name in feats for name in feature_names)]
    positives = sum(y for _, y in usable)
    if len(usable) < 8 or positives == 0 or positives == len(usable):
        return None

    x_raw = [[float(feats[name]) for name in feature_names] for feats, _ in usable]
    y_vec = [float(y) for _, y in usable]
    means, stds, x_norm = _standardize(x_raw)
    n = len(usable)
    d = len(feature_names)
    weights = [0.0] * d
    bias = math.log(positives / (n - positives))

    for step in range(steps):
        grad_w = [0.0] * d
        grad_b = 0.0
        for row, y in zip(x_norm, y_vec):
            pred = _sigmoid(bias + sum(w * x for w, x in zip(weights, row)))
            err = pred - y
            grad_b += err
            for j in range(d):
                grad_w[j] += err * row[j]
        step_lr = lr / (1.0 + 0.002 * step)
        bias -= step_lr * (grad_b / n)
        for j in range(d):
            weights[j] -= step_lr * ((grad_w[j] / n) + (l2 / n) * weights[j])

    return {
        "features": list(feature_names),
        "means": [round(m, 6) for m in means],
        "stds": [round(s, 6) for s in stds],
        "weights": [round(w, 6) for w in weights],
        "bias": round(bias, 6),
        "temperature": 1.0,
        "sample_count": n,
    }


def _brier_and_ece(rows: list[dict[str, Any]], bins: int = 10) -> tuple[float | None, float | None]:
    binary = [r for r in rows if r["label"] in {"human", "ai"}]
    if not binary:
        return None, None
    brier = sum(((float(r["prediction"]["risk_score"]) / 100.0) - (1.0 if r["label"] == "ai" else 0.0)) ** 2
                for r in binary) / len(binary)
    ece = 0.0
    for idx in range(bins):
        low, high = idx / bins, (idx + 1) / bins
        bucket = [r for r in binary if low <= float(r["prediction"]["risk_score"]) / 100.0 < high
                  or (idx == bins - 1 and float(r["prediction"]["risk_score"]) == 100.0)]
        if bucket:
            avg_conf = sum(float(r["prediction"]["risk_score"]) / 100.0 for r in bucket) / len(bucket)
            avg_acc = sum(1.0 for r in bucket if r["label"] == "ai") / len(bucket)
            ece += (len(bucket) / len(binary)) * abs(avg_conf - avg_acc)
    return round(brier, 4), round(ece, 4)


def train_and_evaluate(
    rows: list[dict[str, Any]],
    *,
    train_splits: tuple[str, ...] = ("train", "calibration"),
    test_split: str = "test",
    threshold: float = 70.0,
    l2: float = 1.5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_rows(rows)
    normalized = [_normalize_row_prediction(row) for row in rows]
    fit_rows = [r for r in normalized if r["split"] in train_splits and r["label"] in {"human", "ai"}]
    if len(fit_rows) < 8:
        raise ValueError(f"Insufficient labeled binary samples in splits {train_splits}")

    extracted = [
        (r.get("language", "default"), extract_calibration_features(r["prediction"], r["prediction"].get("probability")), 1 if r["label"] == "ai" else 0)
        for r in fit_rows
    ]

    profiles: dict[str, Any] = {}
    default_profile = fit_logistic_profile([(f, y) for _, f, y in extracted], BASE_FEATURE_NAMES, l2=l2)
    if default_profile is None:
        raise ValueError("Unable to fit default calibration profile")
    profiles["default"] = default_profile

    for lang in sorted({lang for lang, _, _ in extracted if lang != "default"}):
        lang_samples = [(f, y) for sample_lang, f, y in extracted if sample_lang == lang]
        prof = fit_logistic_profile(lang_samples, BASE_FEATURE_NAMES, l2=l2)
        if prof is not None:
            profiles[lang] = prof

    # 若训练数据包含实测原文概率特征（以及可选 Binoculars），自动额外拟合 probability_profiles。
    prob_profiles: dict[str, Any] = {}
    has_bino = any("binoculars_score" in f for _, f, _ in extracted)
    prob_feature_names = BASE_FEATURE_NAMES + PROBABILITY_EXTRA_FEATURES + (BINOCULARS_EXTRA_FEATURES if has_bino else [])
    default_prob = fit_logistic_profile([(f, y) for _, f, y in extracted], prob_feature_names, l2=l2)
    if default_prob is not None:
        prob_profiles["default"] = default_prob
        for lang in sorted({lang for lang, _, _ in extracted if lang != "default"}):
            lang_samples = [(f, y) for sample_lang, f, y in extracted if sample_lang == lang]
            prof = fit_logistic_profile(lang_samples, prob_feature_names, l2=l2)
            if prof is not None:
                prob_profiles[lang] = prof

    model: dict[str, Any] = {
        "version": "calibration_v1",
        "train_splits": list(train_splits),
        "train_sample_count": len(fit_rows),
        "uses_probability": bool(prob_profiles),
        "profiles": profiles,
    }
    if prob_profiles:
        model["probability_profiles"] = prob_profiles

    eval_rows = [r for r in normalized if r["split"] == test_split]
    report: dict[str, Any] = {"train_samples": len(fit_rows), "test_split": test_split, "threshold": threshold}
    if eval_rows:
        before_summary = summarize(eval_rows, threshold)
        before_brier, before_ece = _brier_and_ece(eval_rows)
        calibrated_eval = []
        for r in eval_rows:
            pred_copy = json.loads(json.dumps(r["prediction"]))
            calibrated = apply_document_calibration(pred_copy, pred_copy.get("probability"), model=model)
            calibrated_eval.append({**r, "prediction": calibrated})
        after_summary = summarize(calibrated_eval, threshold)
        after_brier, after_ece = _brier_and_ece(calibrated_eval)
        report["before"] = {**before_summary, "brier_score": before_brier, "ece": before_ece}
        report["after"] = {**after_summary, "brier_score": after_brier, "ece": after_ece}
    return model, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL or JSONL.GZ labeled predictions file")
    parser.add_argument("--output", type=Path, required=True, help="Output calibration model JSON path")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--threshold", type=float, default=70.0)
    parser.add_argument("--l2", type=float, default=1.5)
    args = parser.parse_args()

    opener = gzip.open if args.input.suffix == ".gz" else open
    with opener(args.input, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    model, report = train_and_evaluate(rows, test_split=args.test_split, threshold=args.threshold, l2=args.l2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model_path": str(args.output), "report": report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
