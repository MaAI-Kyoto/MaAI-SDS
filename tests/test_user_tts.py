"""音声入力モード tts（ユーザー役の TTS の声をユーザーの声として流す）と、その台本。"""

from __future__ import annotations

import unittest

import numpy as np

from maai_sds.audio.user_tts_feed import UserTtsFeed
from maai_sds.dialog import settings as vds
from maai_sds.dialog.user_tts_script import (
    TRIGGER_AFTER_PREV,
    TRIGGER_SYSTEM_END,
    TRIGGER_SYSTEM_START,
    UserTtsScriptRunner,
    parse_script,
)


class FeedTest(unittest.TestCase):
    def test_silence_then_utterances_back_to_back(self) -> None:
        feed = UserTtsFeed(4)
        block, notes = feed.take_block()
        self.assertEqual(block.tolist(), [0.0] * 4)
        self.assertEqual(notes, [])
        feed.add("a", "こんにちは", np.full(6, 0.5, dtype=np.float32))
        feed.add("b", "うん", np.full(3, -0.5, dtype=np.float32))
        block, notes = feed.take_block()
        self.assertEqual(block.tolist(), [0.5] * 4)
        self.assertEqual(notes, [("started", "a", "こんにちは")])
        # 1 つ目の残り 2 個のあとに、2 つ目を続けて詰める
        block, notes = feed.take_block()
        self.assertEqual(block.tolist(), [0.5, 0.5, -0.5, -0.5])
        self.assertEqual(notes, [("finished", "a", "こんにちは"), ("started", "b", "うん")])
        block, notes = feed.take_block()
        self.assertEqual(block.tolist(), [-0.5, 0.0, 0.0, 0.0])
        self.assertEqual(notes, [("finished", "b", "うん")])
        self.assertFalse(feed.busy)


class ScriptTest(unittest.TestCase):
    SCRIPT = """
# きっかけ  待つ秒  台詞
開始          1.0   こんにちは
システム終了   0.5   ラーメンが好きなんです  # 行末のコメント
システム開始   1.0   あっそれよりも、おすすめの店ある？
前の台詞の後   2.0   うん
"""

    def test_parse(self) -> None:
        lines = parse_script(self.SCRIPT)
        self.assertEqual([(ln.trigger, ln.delay_sec, ln.text) for ln in lines], [
            ("start", 1.0, "こんにちは"),
            ("system_end", 0.5, "ラーメンが好きなんです"),
            ("system_start", 1.0, "あっそれよりも、おすすめの店ある？"),
            ("after_prev", 2.0, "うん"),
        ])

    def test_parse_errors_name_the_line(self) -> None:
        with self.assertRaisesRegex(ValueError, "2 行目.*きっかけ「あとで」"):
            parse_script("開始 0 やあ\nあとで 1 うん")
        with self.assertRaisesRegex(ValueError, "1 行目.*数ではありません"):
            parse_script("開始 すぐ やあ")
        with self.assertRaisesRegex(ValueError, "1 行目.*3 つ"):
            parse_script("開始 1.0")
        with self.assertRaisesRegex(ValueError, "台詞がありません"):
            parse_script("# だけ\n\n")

    def test_runner_waits_for_each_trigger_after_the_previous_line(self) -> None:
        now = [0.0]
        said: list[str] = []
        runner = UserTtsScriptRunner(parse_script(self.SCRIPT), said.append, clock=lambda: now[0])
        runner.start()
        now[0] = 0.9
        runner.tick()
        self.assertEqual(said, [])
        now[0] = 1.0
        runner.tick()
        self.assertEqual(said, ["こんにちは"])
        # 2 行目はシステム終了を待つ。システム開始では進まない
        runner.on_trigger(TRIGGER_SYSTEM_START)
        now[0] = 5.0
        runner.tick()
        self.assertEqual(len(said), 1)
        self.assertIn("システム終了", runner.status())
        runner.on_trigger(TRIGGER_SYSTEM_END)
        now[0] = 5.4
        runner.tick()
        self.assertEqual(len(said), 1)
        now[0] = 5.5
        runner.tick()
        self.assertEqual(said[-1], "ラーメンが好きなんです")
        # 3 行目：システム開始の 1 秒後（割り込み）
        runner.on_trigger(TRIGGER_SYSTEM_START)
        now[0] = 6.5
        runner.tick()
        self.assertEqual(said[-1], "あっそれよりも、おすすめの店ある？")
        # 4 行目：前の台詞を言い終えた 2 秒後
        runner.on_trigger(TRIGGER_AFTER_PREV)
        now[0] = 8.5
        runner.tick()
        self.assertEqual(said[-1], "うん")
        self.assertTrue(runner.finished)
        self.assertFalse(runner.running)
        self.assertIn("すべて言い終えました", runner.status())

    def test_stop_halts_the_script(self) -> None:
        now = [0.0]
        said: list[str] = []
        runner = UserTtsScriptRunner(parse_script("開始 1.0 やあ"), said.append, clock=lambda: now[0])
        runner.start()
        runner.stop()
        now[0] = 5.0
        runner.tick()
        self.assertEqual(said, [])


class TriggerMappingTest(unittest.TestCase):
    def test_events_to_triggers(self) -> None:
        try:
            from maai_sds.gui.user_tts_mixin import user_tts_trigger_of
        except ImportError:  # pragma: no cover - PySide6 が無い環境
            self.skipTest("PySide6 is not installed")
        self.assertEqual(user_tts_trigger_of({"type": "latency", "kind": "tts", "value": 0.2}), "system_start")
        self.assertIsNone(user_tts_trigger_of({"type": "latency", "kind": "tts", "value": None}))
        self.assertEqual(user_tts_trigger_of({"type": "latency", "kind": "interrupt"}), "system_end")
        self.assertIsNone(user_tts_trigger_of({"type": "tts_mmd_send_complete", "complete_kind": "segment"}))
        self.assertEqual(user_tts_trigger_of({"type": "tts_mmd_send_complete", "complete_kind": ""}), "system_end")
        self.assertEqual(
            user_tts_trigger_of({"type": "tts_mmd_send_complete", "complete_kind": "nonstream_played"}), "system_end"
        )
        self.assertEqual(user_tts_trigger_of({"type": "user_tts_finished", "text": "うん"}), "after_prev")
        self.assertIsNone(user_tts_trigger_of({"type": "request_nonstream_tts", "source": "maai_backchannel"}))


class SettingsTest(unittest.TestCase):
    def test_tts_mode_config(self) -> None:
        cfg = {
            "audio_input_mode": "tts",
            "user_tts_engine": "VOICEVOX-Core",
            "user_tts_voice": "3",
            "tts_voice_voicevox_core": "8",
        }
        out = vds.build_audio_input_worker_config(cfg)
        self.assertEqual(out["input_mode"], "tts")
        self.assertFalse(out["start_paused"])
        self.assertTrue(out["wav_local_playback"])
        spec = out["user_tts"]
        self.assertEqual(spec["engine"], "VOICEVOX-Core")
        self.assertEqual(spec["inputs"]["voice"], "3")  # ユーザー役の話者がシステムの声より優先
        self.assertNotIn("tcp_host", out)
        # マイク用の処理はかけない
        out = vds.build_audio_input_worker_config(
            {**cfg, "audio_input_noise_suppression": "webrtc", "audio_input_enable_aec": True, "audio_input_gain": 3}
        )
        self.assertEqual((out["noise_suppression"], out["enable_aec"], out["input_gain"]), ("off", False, 1.0))
        # 話者が空ならシステムの声の設定を使う。スピーカーは切れる・Web（Docker）では鳴らさない
        out = vds.build_audio_input_worker_config({**cfg, "user_tts_voice": "", "user_tts_local_playback": False})
        self.assertFalse(out["wav_local_playback"])
        out = vds.build_audio_input_worker_config(cfg, force_browser_mic=True)
        self.assertEqual(out["input_mode"], "tts")
        self.assertFalse(out["wav_local_playback"])

    def test_numeric_voice_is_not_sent_to_a_named_voice_engine(self) -> None:
        """Kokoro などは話者を名前で指定する。番号が入っていたら使わず、システムの話者で読み上げる。"""
        cfg = {"audio_input_mode": "tts", "user_tts_engine": "Kokoro-RealtimeTTS", "user_tts_voice": "0",
               "tts_voice_kokoro_realtimetts": "jf_alpha"}
        spec = vds.build_user_tts_spec(cfg)
        self.assertEqual(spec["inputs"]["voice"], "jf_alpha")
        self.assertIn("「0」", spec["note"])
        spec = vds.build_user_tts_spec({**cfg, "user_tts_voice": "jm_kumo"})
        self.assertEqual(spec["inputs"]["voice"], "jm_kumo")
        self.assertEqual(spec["note"], "")
        # VOICEVOX Core は番号で指定する
        spec = vds.build_user_tts_spec({**cfg, "user_tts_engine": "VOICEVOX-Core", "user_tts_voice": "3"})
        self.assertEqual((spec["inputs"]["voice"], spec["note"]), ("3", ""))
        self.assertEqual(set(vds.USER_TTS_VOICE_HINTS), set(vds.USER_TTS_ENGINES) - {"Tsukasa", "LFM2.5-Audio", "Phonon-40M"})

    def test_engine_list_matches_the_tts_worker(self) -> None:
        from maai_sds.tts.worker import ENGINE_FACTORIES

        self.assertEqual(set(vds.USER_TTS_ENGINES), set(ENGINE_FACTORIES))


if __name__ == "__main__":
    unittest.main()
