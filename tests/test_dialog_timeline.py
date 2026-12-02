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
            rec.stop()
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            kinds = [r["type"] for r in rows]
            self.assertEqual(kinds, ["session_start", "asr_result", "maai_result", "llm_done", "session_stop"])
            self.assertEqual(rows[0]["tts_engine"], "VOICEVOX-Core")
            self.assertEqual(set(rows[2]) - {"type", "t"}, {"p_now", "p_future"})
            self.assertNotIn("history", rows[3])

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
            {"type": "turn", "t": base + 6.4, "probability": 0.81},
            # 読み上げは返事を作り終える前に始まる
            {"type": "speech_segment", "channel": "system", "t": base + 9.0, "start": base + 7.0, "end": base + 8.9},
            {"type": "llm_done", "t": base + 7.5, "assistant_text": "本当に寒いですね。"},
            {"type": "nod_trigger_visual", "t": base + 4.5, "count": 2},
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
            self.assertIn(("5.800", "先読み開始", ""), labels)
            self.assertIn(("5.000", "相槌", "うん"), labels)
            self.assertIn(("4.500", "頷き", "2 回"), labels)
            self.assertIn(("8.000", "割り込み", ""), labels)

            with open(out["turns_csv"], encoding="utf-8-sig") as fh:
                turn = list(csv.reader(fh))[1]
            # 話し終わり 6.0 → ターン取得 6.4 → 話し始め 7.0（相槌の 5.1 は返事に数えない）
            self.assertEqual(turn[:4], ["6.400", "0.81", "6.000", "7.000"])
            self.assertEqual(turn[4:], ["0.400", "0.600", "1.000"])

    def test_video_start_from_an_obs_file_name_and_offset(self) -> None:
        self.assertEqual(tl.parse_video_start("C:/rec/2026-12-02 10-00-05.mp4"),
                         tl.parse_video_start("2026-12-02T10:00:05"))
        with tempfile.TemporaryDirectory() as tmp:
            base = 1_800_000_000.0
            path = self._write(Path(tmp), base)
            out = tl.export(path, video_start=base - 2.0, offset=0.5)
            md = out["conversation"].read_text(encoding="utf-8")
            self.assertIn("| 00:03.70 | システム | こんにちは。 |", md)  # 1.2 + 2.0 + 0.5


if __name__ == "__main__":
    unittest.main()
