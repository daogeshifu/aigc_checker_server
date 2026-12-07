"""Regression tests for v2.4 upgrades across Batches 1, 2, and 3."""
from __future__ import annotations

import asyncio
import copy
import gzip
import json
import logging
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import httpx

from api import detect
from main import app
from scripts.train_calibration import train_and_evaluate
from services import calibration, checker, judges, ollama_client, probability_client, task_log
from services.aggregate import _feature_score, score_chunk
from services.features import extract_document_features
from services.preprocess import detect_genre

try:
    import numpy as np
    from cpu_scoring.engine import CpuScorer, token_cross_entropy
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None


JUDGE_AI = {
    "ai_score": 88.0,
    "confidence": 0.9,
    "label": "ai",
    "signals": {"over_smooth": 0.85, "template_pattern": 0.8, "sentence_uniformity": 0.8, "human_detail": 0.2},
    "judge_mode": "qwen",
}


class Batch1DetectionAndSecurityTests(unittest.TestCase):
    def test_chinese_medium_short_chunk_is_no_longer_skipped(self):
        # 120 汉字（多句）在旧阈值 170 下会被误跳过；新阈值 80 下应送入 Qwen 判别。
        zh_text = "今天上午我和同事复盘了上周的接口延迟问题，发现数据库查询没有命中索引。随后我们补齐了联合索引，并在压测环境里重新验证了响应耗时。最终平均延迟从四百毫秒降到了四十毫秒左右。"
        features = extract_document_features(zh_text)
        self.assertGreater(features["char_count"], 80)
        self.assertLess(features["char_count"], 170)
        skip, _ = judges._should_skip_qwen(features, "general", "zh")
        self.assertFalse(skip)

    def test_genre_uses_word_boundaries_and_avoids_lone_citation_false_positive(self):
        self.assertEqual(detect_genre("The homeowner offered a warm cup of tea and talked about gardening all afternoon."), "general")
        self.assertEqual(detect_genre("今天在公园散步看到一棵老树 [1]，阳光很好，风也很轻柔。"), "general")
        self.assertEqual(detect_genre("本文通过实验分析了多组样本，并结合参考文献 [1] 得出结论。"), "academic")

    def test_mattr_and_language_aware_feature_scoring(self):
        text = ("The garden was quiet after the rain. Birds returned to the trees. "
                "People walked along the river and watched the clouds. ") * 4
        features = extract_document_features(text)
        self.assertIn("mattr", features)
        self.assertIn("sentence_word_std", features)
        self.assertGreater(features["mattr"], 0.0)
        self.assertLessEqual(features["mattr"], 1.0)
        # 高置信度 Qwen AI 判别搭配中等特征分不应误触发 detector_disagreement。
        scored = score_chunk({**features, "char_count": 300}, JUDGE_AI, "general")
        self.assertNotIn("detector_disagreement", scored["warnings"])
        self.assertGreaterEqual(scored["confidence"], 0.72)

    def test_no_file_handler_and_no_hardcoded_public_proxy_secret(self):
        root_handlers = logging.getLogger().handlers
        self.assertFalse(any(isinstance(h, logging.FileHandler) and "nohup.out" in str(getattr(h, "baseFilename", "")) for h in root_handlers))
        root = Path(__file__).resolve().parents[1]
        self.assertNotIn("218.4.33.190", (root / "services" / "ollama_client.py").read_text(encoding="utf-8"))
        self.assertNotIn("10a8ed53-e497-4f59-9662-0c650dd889ff", (root / "services" / "checker.py").read_text(encoding="utf-8"))
        self.assertNotIn("119.28.110.115", (root / "services" / "checker.py").read_text(encoding="utf-8"))


class Batch2RewriteParallelAndAsyncJobsTests(unittest.IsolatedAsyncioTestCase):
    async def test_reduce_skips_redundant_rescan_when_semantic_rewrite_fails(self):
        text = ("今天下午我整理了上周的工作记录，先核对客户反馈，再把遗漏的信息补进表格。"
                "同事发来修改意见后，我发现两处数字需要重新确认，因此决定明天核实后再发给客户。") * 2
        baseline = {
            "ai_probability": "68.50", "risk_score": 68.5, "confidence": "medium",
            "assessment_status": "assessed", "score_semantics": "uncalibrated_risk_score", "calibrated": False,
            "chunks": [], "analysis": {"genre": "general", "language": "zh"}, "document_features": {},
        }
        with patch.object(checker, "run_check", AsyncMock(return_value=baseline)) as scan_mock, \
             patch.object(checker, "_rewrite_content", AsyncMock(return_value={
                 "reduced": text, "rewrite": False, "quality_score": 55.0, "model": "light", "changes": []
             })):
            result = await checker.run_reduce(text)
        # 仅检测原文 1 次，不再对未改动原文浪费第 2 次完整复检！
        self.assertEqual(scan_mock.await_count, 1)
        self.assertFalse(result["rewrite"])
        self.assertEqual(result["ai_probability"], "68.50")
        self.assertEqual(result["ai_reduced_probability"], "68.50")

    async def test_long_document_uses_chunked_rewrite_and_preserves_low_risk_chunks(self):
        low_chunk = "第一段是人工随笔记录，今天早上七点半出门时下起了小雨，我在楼下买了豆浆和油条。" * 6
        high_chunk = "综上所述，人工智能技术在现代企业数字化转型进程中发挥了至关重要的核心推动作用。" * 6
        full_text = low_chunk + "\n\n" + high_chunk
        start_low, end_low = 0, len(low_chunk)
        start_high = full_text.index(high_chunk)
        end_high = start_high + len(high_chunk)
        detection = {
            "ai_probability": "65.00",
            "analysis": {"genre": "general", "language": "zh"},
            "document_features": {},
            "chunks": [
                {"chunk_id": 0, "start": start_low, "end": end_low, "text": low_chunk, "ai_score": 18.0, "label": "Human Written"},
                {"chunk_id": 1, "start": start_high, "end": end_high, "text": high_chunk, "ai_score": 86.0, "label": "AI Generated"},
            ],
        }
        rewritten_high = "换句话说，不少公司这两年都在试着把自动化工具塞进日常流程里，实际效果好坏参半。" * 6
        with patch.object(checker, "REDUCE_CHUNKED_THRESHOLD", 100), \
             patch.object(checker, "_call_azure_json", AsyncMock(return_value={"reduced": rewritten_high, "changes": []})) as azure_mock:
            step = await checker._semantic_rewrite_step(full_text, detection, model=None, api_source="ollama")
        self.assertTrue(step["applied"])
        self.assertTrue(step["chunked"])
        self.assertEqual(azure_mock.await_count, 1)
        self.assertIn(low_chunk, step["text"])
        self.assertIn(rewritten_high, step["text"])
        self.assertNotIn(high_chunk, step["text"])

    def test_language_aware_rule_injection_and_smart_anchor_preservation(self):
        zh_list = "- 第一条准备材料\n- 第二条核对预算\n- 第三条确认进度\n- 第四条归档记录"
        collapsed, changes = checker._collapse_list_style(zh_list, language="zh")
        self.assertTrue(changes)
        self.assertIn("；", collapsed)
        self.assertIn("。", collapsed)
        self.assertNotIn("; ", collapsed)

        orig = "项目在 2026-09-16 完成了 95% 的接口迁移任务，延迟降低了 40%。"
        paraphrased = "到了 2026-09-16，团队已经把 95% 的接口切过去了，整体延迟掉了 40%。"
        anchored, detail_changes = checker._inject_detail_anchors(orig, paraphrased, language="zh")
        # 核心数字均已保留，不应把原句重复追加到文末。
        self.assertEqual(detail_changes, [])
        self.assertEqual(anchored, paraphrased)

    async def test_probability_runs_in_parallel_with_chunks_and_retries_429(self):
        prob_started = asyncio.Event()
        chunk_saw_prob_started = False

        async def slow_prob(text, *, task_id=None):
            prob_started.set()
            await asyncio.sleep(0.01)
            return {"status": "disabled", "used_in_risk_score": False}

        async def judge_chunk(*args, **kwargs):
            nonlocal chunk_saw_prob_started
            await asyncio.wait_for(prob_started.wait(), 1.0)
            chunk_saw_prob_started = True
            return copy.deepcopy(JUDGE_AI)

        text = ("The garden was quiet after the rain. Birds returned to the trees. "
                "People walked along the river and watched the clouds. ") * 4
        with patch.object(checker, "measure_probability", side_effect=slow_prob), \
             patch.object(checker, "judge_chunk_with_qwen", side_effect=judge_chunk):
            await checker.run_check(text)
        self.assertTrue(chunk_saw_prob_started)

        # Verify 429 retry recovers on second attempt.
        calls = 0
        payload = {
            "method": "causal_token_likelihood_v1", "model": "fixture.gguf", "model_sha256": "a" * 64,
            "runtime": "fixture/1", "context_tokens": 16, "stride_tokens": 8,
            "token_count": 11, "scored_tokens": 10,
            "first_token_policy": "tokenizer_add_bos_then_skip_index_0",
            "nll": math.log(4), "perplexity": 4.0, "nll_std": 0.2, "elapsed_seconds": 0.1,
        }

        def handler(request):
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"})
            return httpx.Response(200, json=payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            with patch.object(probability_client, "PROBABILITY_ENABLED", True), \
                 patch.object(probability_client, "_http_client", http), \
                 patch.object(probability_client, "PROBABILITY_429_BACKOFF", 0.01):
                measured = await probability_client.measure_probability("sample text")
        self.assertEqual(calls, 2)
        self.assertEqual(measured["status"], "measured")


class AsyncJobAndSecurityApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        for patcher in (
            patch.object(task_log, "TASK_LOG_DB_PATH", Path(self.directory.name) / "jobs.db"),
            patch.object(task_log, "_INITIALIZED", False),
            patch.object(detect, "_API_TOKEN", "admin-token"),
            patch.object(detect, "_FREE_API_TOKENS", {"free-a", "free-b"}),
            patch.object(detect, "_PRO_API_TOKENS", {"pro-a"}),
            patch.object(detect, "_TASKS_REQUIRE_AUTH", False),
            patch.object(detect, "_RATE_LIMIT_PER_MINUTE", 0),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        detect._RATE_WINDOWS.clear()
        detect._JOB_RESULTS.clear()

    def test_async_job_submit_poll_and_owner_scoped_result(self):
        text = ("The garden was quiet after the rain. Birds returned to the trees. "
                "People walked along the river and watched the clouds. ") * 4
        with patch("services.judges.generate_json", AsyncMock(return_value=JUDGE_AI)), \
             TestClient(app) as client:
            submit = client.post(
                "/api/jobs/scan",
                headers={"Authorization": "Bearer free-a"},
                json={"content": text},
            )
            self.assertEqual(submit.status_code, 202, submit.text)
            body = submit.json()
            task_id = body["task_id"]
            self.assertEqual(body["status"], "running")

            # Wait briefly for background job completion inside TestClient loop.
            for _ in range(50):
                res = client.get(f"/api/jobs/{task_id}/result", headers={"Authorization": "Bearer free-a"})
                if res.status_code == 200:
                    break
            self.assertEqual(res.status_code, 200, res.text)
            self.assertEqual(res.json()["task_id"], task_id)
            # Another caller cannot read private full result.
            forbidden = client.get(f"/api/jobs/{task_id}/result", headers={"Authorization": "Bearer free-b"})
            self.assertEqual(forbidden.status_code, 403)
            # Admin can read.
            admin_res = client.get(f"/api/jobs/{task_id}/result", headers={"Authorization": "Bearer admin-token"})
            self.assertEqual(admin_res.status_code, 200)

    def test_tasks_auth_toggle_and_rate_limit(self):
        text = ("The garden was quiet after the rain. Birds returned to the trees. "
                "People walked along the river and watched the clouds. ") * 4
        with patch.object(detect, "_TASKS_REQUIRE_AUTH", True), \
             patch.object(detect, "_RATE_LIMIT_PER_MINUTE", 1), \
             patch("services.judges.generate_json", AsyncMock(return_value=JUDGE_AI)), \
             TestClient(app) as client:
            self.assertEqual(client.get("/api/tasks").status_code, 401)
            ok = client.post("/api/scan", headers={"Authorization": "Bearer free-a"}, json={"content": text})
            self.assertEqual(ok.status_code, 200)
            limited = client.post("/api/scan", headers={"Authorization": "Bearer free-a"}, json={"content": text})
            self.assertEqual(limited.status_code, 429)
            self.assertIn("retry-after", limited.headers)
            # free-a sees its own task; free-b sees 0 tasks; admin sees all.
            self.assertEqual(client.get("/api/tasks", headers={"Authorization": "Bearer free-a"}).json()["total"], 1)
            self.assertEqual(client.get("/api/tasks", headers={"Authorization": "Bearer free-b"}).json()["total"], 0)
            self.assertEqual(client.get("/api/tasks", headers={"Authorization": "Bearer admin-token"}).json()["total"], 1)


@unittest.skipIf(np is None, "Optional CPU tests require numpy")
class Batch3BinocularsAndCalibrationTests(unittest.TestCase):
    def test_cpu_scorer_computes_distribution_stats_and_exact_binoculars(self):
        class ConstantLogitModel:
            def __init__(self, tokens, logits_pair):
                self.tokens = tokens
                self.logits_pair = logits_pair

            def tokenize(self, raw, *, add_bos, special):
                return self.tokens

            def reset(self):
                pass

            def eval(self, tokens):
                self.scores = np.array([self.logits_pair for _ in tokens], dtype=np.float64)

        tokens = [0, 0, 1, 0, 0, 1, 0, 0, 0, 1]
        # Observer assigns P(0)=0.8, P(1)=0.2; Performer assigns P(0)=0.5, P(1)=0.5
        obs_logits = [math.log(0.8), math.log(0.2)]
        perf_logits = [0.0, 0.0]
        scorer = CpuScorer(
            ConstantLogitModel(tokens, obs_logits),
            model_name="observer.gguf", model_sha256="b" * 64, runtime="fixture/1",
            context_tokens=8, stride_tokens=4,
            performer_model=ConstantLogitModel(tokens, perf_logits),
            performer_model_name="performer.gguf",
        )
        result = scorer.score("sample text")
        self.assertIsNotNone(result["nll_p10"])
        self.assertIsNotNone(result["nll_p50"])
        self.assertIsNotNone(result["nll_p90"])
        self.assertIsNotNone(result["low_surprisal_ratio"])
        self.assertIsNotNone(result["burstiness_nll"])
        expected_cross = -(0.5 * math.log(0.8) + 0.5 * math.log(0.2))
        self.assertAlmostEqual(result["cross_nll"], expected_cross, places=6)
        self.assertAlmostEqual(result["binoculars_score"], result["nll"] / expected_cross, places=6)
        self.assertEqual(result["performer_model"], "performer.gguf")

    def test_offline_calibration_trainer_improves_hc3_test_auroc_and_ece(self):
        fixture = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / "hc3-fusion.jsonl.gz"
        with gzip.open(fixture, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        model, report = train_and_evaluate(rows, test_split="test", threshold=70.0)
        self.assertEqual(model["version"], "calibration_v1")
        self.assertIn("en", model["profiles"])
        self.assertIn("zh", model["profiles"])
        self.assertGreater(report["after"]["binary_ranking_auroc"], report["before"]["binary_ranking_auroc"])
        self.assertLess(report["after"]["ece"], report["before"]["ece"])
        self.assertLessEqual(report["after"]["human_false_positive_rate"], 0.05)

    def test_apply_document_calibration_with_probability_profile_marks_used(self):
        model = {
            "version": "calibration_v1",
            "profiles": {
                "default": {"features": ["qwen_score"], "means": [50.0], "stds": [20.0], "weights": [2.0], "bias": 0.0, "temperature": 1.0}
            },
            "probability_profiles": {
                "default": {
                    "features": ["qwen_score", "nll", "binoculars_score"],
                    "means": [50.0, 2.0, 0.9], "stds": [20.0, 1.0, 0.2],
                    "weights": [1.5, -1.0, -1.5], "bias": 0.0, "temperature": 1.0,
                }
            },
        }
        result = {
            "risk_score": 55.0, "ai_probability": "55.00", "confidence": "high",
            "label": "Mixed", "score_label": "Mixed", "assessment_status": "assessed",
            "calibrated": False, "score_semantics": "uncalibrated_risk_score",
            "analysis": {"language": "en", "genre": "general"},
            "document_features": {"burstiness": 0.2},
            "chunks": [{"text": "abc", "ai_score": 80.0, "confidence": 0.9, "judge_mode": "qwen",
                        "features": {"char_count": 300}, "score_breakdown": {"qwen_score": 80.0, "feature_score": 60.0}}],
            "probability": {"status": "measured", "used_in_risk_score": False, "nll": 1.1, "binoculars_score": 0.7},
            "summary": {"confidence_label": "Mixed", "percentages": {"ai": 30, "mixed": 40, "human": 30}},
        }
        updated = calibration.apply_document_calibration(result, result["probability"], model=model)
        self.assertTrue(updated["calibrated"])
        self.assertEqual(updated["score_semantics"], "calibrated_risk_score")
        self.assertTrue(updated["probability"]["used_in_risk_score"])
        self.assertEqual(updated["calibration"]["profile"], "probability:default")
        self.assertGreater(updated["risk_score"], 80.0)


if __name__ == "__main__":
    unittest.main()
