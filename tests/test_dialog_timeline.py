"""対話の時系列の記録と、動画編集用の書き出し（dialog/timeline.py）。"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from maai_sds.dialog import timeline as tl


class _Clock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _frame(level: float, n: int = 320) -> list[float]:
    return [level] * n


class RecorderTest(unittest.TestCase):
    def test_keeps_dialogue_events_and_drops_heavy_ones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = _Clock()
            rec = tl.DialogTimelineRecorder(Path(tmp), clock=clock)
            self.assertFalse(rec.active)
            rec.record({"type": "turn", "probability": 0.7})  # 始める前は残さない
            path = rec.start({"tts_engine": "VOICEVOX-Core"})
            rec.record({"type": "asr_result", "text": "こんに", "is_final": False})
            rec.record({"type": "asr_result", "text": "こんにちは", "is_final": True, "segment_start_ts": 1.0})
            rec.record({"type": "maai_result", "p_now": 0.3, "p_future": 0.4, "p_bins": list(range(20)), "extra": "x"})
            rec.record({"type": "history_snapshot", "history": ["a"] * 30})
            rec.record({"type": "llm_done", "assistant_text": "はい。", "history": ["a"]})
            rec.record({"type": "maai_nod_result", "result": {
                "p_nod": 0.6, "nod_range": 0.12, "nod_speed": 0.4, "nod_count_probs": [0.2, 0.7, 0.1],
                "nod_swing_up_prob": 0.3, "maai_mode": "nod_para", "frame_index": 7}})
            rec.stop()
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            kinds = [r["type"] for r in rows]
            self.assertEqual(kinds, ["session_start", "asr_result", "maai_result", "llm_done", "maai_nod_result", "session_stop"])
            self.assertEqual(rows[0]["tts_engine"], "VOICEVOX-Core")
            self.assertEqual(set(rows[2]) - {"type", "t"}, {"p_now", "p_future"})
            self.assertNotIn("history", rows[3])
            # 頷きの予測した形態（nod_*）は全部残し、ほかの値は落とす
            self.assertEqual(set(rows[4]) - {"type", "t"},
                             {"p_nod", "nod_range", "nod_speed", "nod_count_probs", "nod_swing_up_prob"})

    def test_speech_segments_come_from_audio_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = _Clock()
            rec = tl.DialogTimelineRecorder(Path(tmp), clock=clock)
            path = rec.start()
            start = clock.t
            for i in range(150):  # 3 秒：0.5〜2.0 秒だけシステムが話す
                clock.t = start + i * 0.02
                loud = 0.5 <= i * 0.02 < 2.0
                rec.record({"type": "system_audio_frame", "audio": _frame(0.1 if loud else 0.0)})
            rec.stop()
            segs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if json.loads(line)["type"] == "speech_segment"]
            self.assertEqual(len(segs), 1)
            self.assertAlmostEqual(segs[0]["start"] - start, 0.5, delta=0.03)
            self.assertAlmostEqual(segs[0]["end"] - start, 1.98, delta=0.03)

    def test_obs_start_before_the_dialogue_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = _Clock()
            rec = tl.DialogTimelineRecorder(Path(tmp), clock=clock)
            rec.note_obs("obs_record_started")
            clock.t += 2.0
            path = rec.start()
            rec.note_obs("obs_record_stopped", output_path="C:/v/2026-12-02 10-00-00.mp4")
            rec.stop()
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            starts = [r for r in rows if r["type"] == "obs_record_started"]
            self.assertEqual(len(starts), 1)
            self.assertAlmostEqual(starts[0]["t"], clock.t - 2.0)
            self.assertEqual(rows[-2]["output_path"], "C:/v/2026-12-02 10-00-00.mp4")


class HoldersTest(unittest.TestCase):
    """MaAI テストと音声対話のどちらかが動いている間、1 つのファイルに記録を続ける（gui/controller.py）。"""

    def _window(self, folder: Path, clock: _Clock):
        import types

        from maai_sds.gui.controller import MMDAgentController

        win = types.SimpleNamespace(
            _timeline=tl.DialogTimelineRecorder(folder, clock=clock),
            _timeline_holders=set(),
            messages=[],
        )
        win.process_output_signal = types.SimpleNamespace(emit=win.messages.append)
        win._timeline_session_meta = lambda: {"audio_input_mode": "mic", "maai_worker_config": {"mode": "both"}}
        for name in ("_timeline_acquire", "_timeline_release"):
            setattr(win, name, types.MethodType(getattr(MMDAgentController, name), win))
        return win

    def test_one_file_while_either_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = _Clock()
            win = self._window(Path(tmp), clock)
            win._timeline_acquire("maai_test")
            path = win._timeline.path
            clock.t += 1
            win._timeline_acquire("voice_dialog", tts_engine="VOICEVOX-Core")
            win._timeline.record({"type": "turn", "probability": 0.7})
            win._timeline_release("maai_test")
            self.assertTrue(win._timeline.active)  # 音声対話がまだ動いている
            win._timeline_release("voice_dialog")
            self.assertFalse(win._timeline.active)
            win._timeline_release("voice_dialog")  # 2 回目は何もしない
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["type"] for r in rows], [
                "session_start", "maai_test_started", "voice_dialog_started", "turn",
                "maai_test_stopped", "voice_dialog_stopped", "session_stop"])
            # 以前の MaAI テストの表出ログの設定（MaAI ワーカー・入力）は最初の行に残る
            self.assertEqual(rows[0]["maai_worker_config"], {"mode": "both"})
            self.assertEqual(rows[2]["tts_engine"], "VOICEVOX-Core")
            self.assertEqual(len(list(Path(tmp).glob("timeline_*.jsonl"))), 1)
            self.assertTrue(any("保存しました" in m for m in win.messages))


class ExportTest(unittest.TestCase):
    def _write(self, folder: Path, base: float) -> Path:
        ev = [
            {"type": "session_start", "t": base - 1.0},
            {"type": "obs_record_started", "t": base},
            {"type": "request_opening_tts", "t": base + 1.0, "text": "こんにちは。"},
            {"type": "speech_segment", "channel": "system", "t": base + 3.0, "start": base + 1.2, "end": base + 2.8},
            {"type": "asr_result", "t": base + 6.3, "is_final": True, "text": "最近寒いですね",
             "segment_start_ts": base + 4.0, "segment_end_ts": base + 6.0},
            {"type": "request_nonstream_tts", "t": base + 5.0, "assistant_text": "うん", "source": "maai_backchannel"},
            {"type": "speech_segment", "channel": "system", "t": base + 5.6, "start": base + 5.1, "end": base + 5.4},
            {"type": "trigger_llm", "t": base + 5.8, "prefetch": True},
            {"type": "turn", "t": base + 6.2, "probability": 0.3, "from_orchestrator": True},  # プロット用の毎フレームの値
            {"type": "turn", "t": base + 6.4, "probability": 0.81},
            {"type": "turn", "t": base + 6.5, "probability": 0.9, "from_orchestrator": True},
            # 読み上げは返事を作り終える前に始まる
            {"type": "speech_segment", "channel": "system", "t": base + 9.0, "start": base + 7.0, "end": base + 8.9},
            {"type": "llm_done", "t": base + 7.5, "assistant_text": "本当に寒いですね。"},
            {"type": "nod_trigger_visual", "t": base + 4.5, "count": 2},
            {"type": "request_nod_motion", "t": base + 4.5, "count": 2, "range_rad": 0.14, "velocity": 0.49,
             "use_pre_rise": True, "chart_raw_range": 0.05, "chart_raw_speed": 0.4, "chart_swing_up_prob": 0.8,
             "chart_p_nod": 0.66, "scale": 3.0, "speed_scale": 1.2, "buffer_frames": 4},
            {"type": "maai_nod_result", "t": base + 4.4, "p_nod": 0.66, "nod_range": 0.05,
             "nod_count_probs": [0.1, 0.8, 0.1]},
            {"type": "maai_result", "t": base + 4.4, "p_now": 0.2, "p_future": 0.3},
            {"type": "request_interrupt", "t": base + 8.0},
            {"type": "obs_record_stopped", "t": base + 10.0, "output_path": "C:/rec/2026-12-02 10-00-00.mp4"},
        ]
        path = folder / "timeline_20261202_100000.jsonl"
        path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in ev) + "\n", encoding="utf-8")
        return path

    def test_conversation_subtitles_markers_and_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = 1_800_000_000.0
            out = tl.export(self._write(Path(tmp), base))
            md = out["conversation"].read_text(encoding="utf-8")
            self.assertIn("OBS の録画を始めた時刻", md)
            self.assertIn("C:/rec/2026-12-02 10-00-00.mp4", md)
            self.assertIn("| 00:01.20 | システム | こんにちは。 |", md)
            self.assertIn("| 00:04.00 | ユーザー | 最近寒いですね |", md)
            self.assertIn("| 00:05.10 | システム | （相槌）うん |", md)
            # 読み上げが返事の完成より前に始まっても、その音声の始まりに付く
            self.assertIn("| 00:07.00 | システム | 本当に寒いですね。 |", md)

            srt = out["dialogue_srt"].read_text(encoding="utf-8")
            self.assertIn("00:00:07,000 --> 00:00:08,900\nシステム：本当に寒いですね。", srt)

            with open(out["events_csv"], encoding="utf-8-sig") as fh:
                rows = list(csv.reader(fh))[1:]
            labels = [(r[0], r[2], r[3]) for r in rows]
            self.assertIn(("6.400", "ターン取得", "p_now=0.81"), labels)
            self.assertEqual(sum(1 for r in labels if r[1] == "ターン取得"), 1)  # 毎フレームの値は数えない
            self.assertIn(("5.800", "先読み開始", ""), labels)
            self.assertIn(("5.000", "相槌", "うん"), labels)
            self.assertIn(("4.500", "頷き", "2 回・振れ幅 0.140 rad・速さ 0.490・振り上げあり"), labels)
            self.assertEqual(sum(1 for r in labels if r[1] == "頷き"), 1)

            with open(out["nods_csv"], encoding="utf-8-sig") as fh:
                nods = list(csv.reader(fh))
            self.assertEqual(nods[0][:6], ["秒", "時刻", "回数", "振れ幅（rad）", "速さ", "振り上げ"])
            self.assertEqual(nods[1][:8], ["4.500", "00:04.50", "2", "0.1400", "0.4900", "1", "0.0500", "0.4000"])

            with open(out["maai_csv"], encoding="utf-8-sig") as fh:
                frames = list(csv.reader(fh))
            self.assertEqual(frames[0], ["秒", "種類", "p_nod", "nod_range", "nod_count_probs", "p_now", "p_future"])
            self.assertEqual(frames[1], ["4.400", "maai_nod_result", "0.6600", "0.0500", "0.1000/0.8000/0.1000", "", ""])
            self.assertIn(("8.000", "割り込み", ""), labels)

            with open(out["turns_csv"], encoding="utf-8-sig") as fh:
                turns = list(csv.reader(fh))[1:]
            # 返事ごとに 1 行。話し終わり 6.0 → ターン取得 6.4 → 話し始め 7.0（開始の発話と相槌の 5.1 は数えない）
            self.assertEqual(turns, [["7.000", "00:07.00", "返事", "6.000", "6.400", "0.81",
                                      "0.400", "0.600", "1.000", "", "本当に寒いですね。"]])
            self.assertIn("応答の間（ユーザーの話し終わり→システムの話し始め）：中央値 1.00 秒（1 回。", md)

    def test_reply_over_ongoing_user_speech_is_an_overlap(self) -> None:
        base = 1_800_000_000.0
        ev = [
            {"type": "obs_record_started", "t": base},
            {"type": "speech_segment", "channel": "user", "t": base + 2.5, "start": base + 1.0, "end": base + 2.0},
            {"type": "turn", "t": base + 2.3, "probability": 0.7},
            # ユーザーが言い足している途中（2.4〜3.5）で返事が鳴り始める（3.0）
            {"type": "speech_segment", "channel": "user", "t": base + 4.0, "start": base + 2.4, "end": base + 3.5},
            {"type": "speech_segment", "channel": "system", "t": base + 5.0, "start": base + 3.0, "end": base + 4.5},
            {"type": "llm_done", "t": base + 3.2, "assistant_text": "なるほど。"},
            {"type": "speech_segment", "channel": "user", "t": base + 7.0, "start": base + 5.0, "end": base + 6.0},
            {"type": "turn", "t": base + 6.2, "probability": 0.8},
            {"type": "request_scheduled_exit_tts", "t": base + 6.25, "assistant_text": "時間です。"},
            {"type": "speech_segment", "channel": "system", "t": base + 8.0, "start": base + 6.4, "end": base + 7.5},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timeline_x.jsonl"
            path.write_text("\n".join(json.dumps(e) for e in ev) + "\n", encoding="utf-8")
            out = tl.export(path)
            with open(out["turns_csv"], encoding="utf-8-sig") as fh:
                turns = list(csv.reader(fh))[1:]
        self.assertEqual([r[2] for r in turns], ["返事", "終了時の発話"])
        self.assertEqual(turns[0][3], "3.500")
        self.assertEqual(turns[0][8:10], ["-0.500", "1"])
        self.assertEqual(turns[1][3:10], ["6.000", "6.200", "0.80", "0.200", "0.200", "0.400", ""])

    def test_recorder_skips_per_frame_turn_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = tl.DialogTimelineRecorder(Path(tmp), clock=lambda: 1.0)
            rec.start({})
            rec.record({"type": "turn", "probability": 0.3, "from_orchestrator": True})
            rec.record({"type": "turn", "probability": 0.8})
            rec.stop()
            kinds = [(e["type"], e.get("probability")) for e in tl.load(rec.path)]
        self.assertIn(("turn", 0.8), kinds)
        self.assertNotIn(("turn", 0.3), kinds)

    def test_video_start_from_an_obs_file_name_and_offset(self) -> None:
        self.assertEqual(tl.parse_video_start("C:/rec/2026-12-02 10-00-05.mp4"),
                         tl.parse_video_start("2026-12-02T10:00:05"))
        with tempfile.TemporaryDirectory() as tmp:
            base = 1_800_000_000.0
            path = self._write(Path(tmp), base)
            out = tl.export(path, video_start=base - 2.0, offset=0.5)
            md = out["conversation"].read_text(encoding="utf-8")
            self.assertIn("| 00:03.70 | システム | こんにちは。 |", md)  # 1.2 + 2.0 + 0.5

    def test_only_the_chosen_recording_is_exported(self) -> None:
        """1 つの記録に録画が 2 本あるとき、選んだ録画の間だけを書き出す（前の録画の会話・録画名・中央値が混ざらない）。"""
        first, second = 1_800_000_000.0, 1_800_000_100.0
        ev = [
            {"type": "obs_record_started", "t": first},
            {"type": "speech_segment", "channel": "user", "t": first + 2.5, "start": first + 1.0, "end": first + 2.0},
            {"type": "asr_result", "t": first + 2.2, "text": "前の録画", "segment_start_ts": first + 1.0, "segment_end_ts": first + 2.0},
            {"type": "turn", "t": first + 2.5, "probability": 0.7},
            {"type": "llm_done", "t": first + 3.0, "assistant_text": "前の返事。"},
            {"type": "speech_segment", "channel": "system", "t": first + 5.0, "start": first + 4.0, "end": first + 4.8},
            {"type": "obs_record_stopped", "t": first + 10.0, "output_path": "C:/rec/2026-12-02 10-00-00.mp4"},
            {"type": "obs_record_started", "t": second + 0.4},
            {"type": "speech_segment", "channel": "user", "t": second + 2.5, "start": second + 1.0, "end": second + 2.0},
            {"type": "asr_result", "t": second + 2.2, "text": "後の録画", "segment_start_ts": second + 1.0, "segment_end_ts": second + 2.0},
            {"type": "turn", "t": second + 2.3, "probability": 0.8},
            {"type": "llm_done", "t": second + 2.6, "assistant_text": "後の返事。"},
            {"type": "speech_segment", "channel": "system", "t": second + 4.0, "start": second + 2.5, "end": second + 3.5},
            {"type": "obs_record_stopped", "t": second + 10.0, "output_path": "C:/rec/2026-12-02 10-01-40.mp4"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timeline_x.jsonl"
            path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in ev) + "\n", encoding="utf-8")
            self.assertEqual(tl.recordings(tl.load(path)), [first, second + 0.4])
            # OBS のファイル名は秒で切り捨て（second）。録画開始の記録（second + 0.4）と同じ録画とみなす
            md = tl.export(path, video_start=second)["conversation"].read_text(encoding="utf-8")
            self.assertIn("後の録画", md)
            self.assertNotIn("前の録画", md)
            self.assertNotIn("前の返事", md)
            self.assertIn("C:/rec/2026-12-02 10-01-40.mp4", md)
            self.assertIn("中央値 0.50 秒（1 回。", md)
            # 省略すると最初の録画だけ
            md = tl.export(path)["conversation"].read_text(encoding="utf-8")
            self.assertIn("前の録画", md)
            self.assertNotIn("後の録画", md)
            self.assertIn("C:/rec/2026-12-02 10-00-00.mp4", md)


if __name__ == "__main__":
    unittest.main()
