"""Open-vocabulary insertions and the Qwen3-Omni stage, including an opt-in GPU smoke test."""

import base64
import json
import logging
import os
import re
import shutil
import tempfile
import unittest
import wave
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from data_process.codec import encode_opus
from data_process.data_reader import AudioRecord
from data_process.dispatch import annotator
from data_process.rich_asr.utils.insert import TAG, anchor_tags, insert_regex
from data_process.state import annotation_path, append_record, load_rows
from engine.export import export_dataset
from engine.run import DEFAULT_CONFIG, LOG_DIR_NAME, load_config, run_pipeline

SAMPLE = DEFAULT_CONFIG.parents[2] / "assets" / "sample"


class InsertionTests(unittest.TestCase):
    def test_insertions_and_drift_repair(self) -> None:
        text = "等一下，我们现在就开始 scaling 吧。"
        rich = "[放慢语速]等一下，我们现在就开始 [笑着]scaling 吧。"
        for punctuation in ("，", ","):
            result = anchor_tags(
                rich.replace("，", punctuation).replace("[笑着]", "【笑着】"),
                text,
                0.08,
            )
            self.assertIs(result["preserved"], True)
            self.assertEqual(result["rich_text"], rich)
            self.assertEqual(result["drift"] == 0, punctuation == "，")

    def test_trailing_tag_is_moved_before_final_punctuation(self) -> None:
        result = anchor_tags("[低声]你好。[放慢]", "你好。", 0.08)
        self.assertIs(result["preserved"], True)
        self.assertEqual(result["rich_text"], "[低声]你好[放慢]。")
        self.assertIs(anchor_tags("[低声]你好[放慢]", "你好", 0.08)["preserved"], False)

    def test_ambiguous_and_invalid_insertions_do_not_pass(self) -> None:
        for output in (
            "[a[b]]hello",
            "【 hello",
            "[]hello",
            "[  ]hello",
            "h[cues]ello",
            "[a][b]hello",
            "hello",
            "hello[笑]",
            "[声音或表演描述]hello",
            "[原文片段]hello",
            "[slow]totally different",
            "[hey\nthere]hello",
        ):
            with self.subTest(output=output):
                self.assertIs(anchor_tags(output, "hello", 0.08)["preserved"], False)
        self.assertIs(
            anchor_tags("[cue]say [hi]", "say [hi]", 0.08)["preserved"], False
        )

    def test_regex_keeps_whole_words_and_literal_punctuation(self) -> None:
        pattern = insert_regex("好，don't go?")
        self.assertIsNotNone(re.fullmatch(pattern, "[低声]好，[放慢]don't go?"))
        self.assertIsNone(re.fullmatch(pattern, "[低声]好，[放慢]don't go?[笑]"))
        self.assertIsNone(re.fullmatch(pattern, "好，do[x]n't go?"))
        self.assertIsNone(re.fullmatch(pattern, "好，don't go!"))


class QwenStageTests(unittest.TestCase):
    def test_request_contains_actual_wav_and_no_talker(self) -> None:
        cfg = load_config(DEFAULT_CONFIG)
        model = cfg["models"]["qwen3_omni_rich"]
        record = AudioRecord(
            tar_name="a.tar", audio_id="x.opus", data=encode_opus(np.zeros(4800), 48000)
        )

        def serve(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/v1/chat/completions")
            body = json.loads(request.content)
            self.assertEqual(body["modalities"], ["text"])
            self.assertEqual(
                [message["role"] for message in body["messages"]],
                ["system", "user"],
            )
            self.assertIn("只输出一行", body["messages"][0]["content"])
            audio, prompt = body["messages"][1]["content"]
            self.assertIn("测试。", prompt["text"])
            with wave.open(
                BytesIO(base64.b64decode(audio["input_audio"]["data"]))
            ) as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels()), (16000, 1))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "【平静】测试。"},
                            "finish_reason": "stop",
                        }
                    ]
                },
            )

        with httpx.Client(transport=httpx.MockTransport(serve)) as client:
            annotate = annotator(
                client, "http://test", model, cfg["services"]["rich_asr"]["retry"]
            )
            self.assertEqual(
                annotate(record, {"text": "测试。"}),
                {
                    "rich_text": "[平静]测试。",
                    "mode": "anchored",
                    "preserved": True,
                    "drift": 0,
                },
            )
            self.assertIs(annotate(record, {"text": " "})["preserved"], False)

    def test_export_requires_matching_preserved_text(self) -> None:
        for preserved, rich in [
            (False, "[慢]测试。"),
            (True, "[慢]错误。"),
            (True, "[慢]测试。"),
        ]:
            with self.subTest(rich=rich), tempfile.TemporaryDirectory() as tmp:
                cfg = load_config(DEFAULT_CONFIG)
                cfg["data_root"] = tmp
                shard = Path(tmp) / "stage1/sample.tar"
                shard.parent.mkdir()
                shutil.copyfile(SAMPLE / "sample.tar", shard)
                with annotation_path(shard).open("w") as f:
                    append_record(
                        f,
                        {
                            "name": "test.wav",
                            "stage2": {"text": "测试。"},
                            "stage4": {"rich_text": rich, "preserved": preserved},
                        },
                    )
                self.assertEqual(export_dataset(cfg, Path(tmp) / "out").exported, 1)
                row = json.loads((Path(tmp) / "out/sample.jsonl").read_text())
                self.assertEqual(row["text"], "测试。")
                self.assertEqual(
                    row["meta"].get("rich_text"),
                    rich if preserved and rich.endswith("测试。") else None,
                )

    @unittest.skipUnless(
        os.environ.get("SHORE_TEST_RICH_LIVE") == "1",
        "requires local sgl-omni and Qwen3-Omni weights",
    )
    def test_live_stage4_and_export(self) -> None:
        cfg = load_config(DEFAULT_CONFIG)
        cfg["stages"] = [s for s in cfg["stages"] if s["name"] != "stage3"]
        sample = json.loads((SAMPLE / "sample.jsonl").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            cfg["data_root"] = tmp
            shard = Path(tmp) / "stage1/sample.tar"
            shard.parent.mkdir()
            shutil.copyfile(SAMPLE / "sample.tar", shard)
            with annotation_path(shard).open("w") as f:
                append_record(
                    f, {"name": sample["name"], "stage2": {"text": sample["text"]}}
                )
            try:
                run_pipeline(cfg, "stage4", 1, False)
            except RuntimeError:
                log = Path(tmp) / LOG_DIR_NAME / "stage4.log"
                if log.exists():
                    logging.getLogger(__name__).error(
                        "Backend log tail:\n%s", log.read_text()[-8000:]
                    )
                raise
            result = load_rows(annotation_path(shard))[sample["name"]]["stage4"]
            logging.getLogger(__name__).info("Qwen3-Omni: %s", result)
            self.assertIs(result["preserved"], True, result)
            self.assertEqual(TAG.sub("", result["rich_text"]), sample["text"])
            self.assertEqual(export_dataset(cfg, Path(tmp) / "out").exported, 1)
            row = json.loads((Path(tmp) / "out/sample.jsonl").read_text())
            self.assertEqual(row["text"], sample["text"])
            self.assertIsNone(row["words"])
            self.assertEqual(row["meta"]["rich_text"], result["rich_text"])
            with patch(
                "engine.run.launch", side_effect=AssertionError("unexpected restart")
            ):
                run_pipeline(cfg, "stage4", 1, False)
