"""ブラウザ・リモートのマイクのサンプル数を実時間にそろえる（audio/realtime_gap.py）。"""

from __future__ import annotations

import unittest

from maai_sds.audio.realtime_gap import RealtimeGapFiller

RATE = 16000
FRAME = 320  # 20 ms


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _run(filler: RealtimeGapFiller, clock: _Clock, seconds: float, ratio: float) -> int:
    """20 ms ごとに、実時間の `ratio` 倍のサンプルが届く。足した無音を含む合計サンプル数を返す。"""
    total = 0
    carry = 0.0
    for _ in range(int(seconds * 50)):
        clock.t += 0.02
        carry += FRAME * ratio
        n = int(carry)
        carry -= n
        total += filler.gap_before(n) + n
    return total


class RealtimeGapFillerTest(unittest.TestCase):
    def test_a_short_browser_mic_is_kept_at_real_time(self) -> None:
        # Docker で測った 0.5 % 少ない状態が 10 分続いても、ずれは足す前の上限（0.1 秒）を超えない
        clock = _Clock()
        filler = RealtimeGapFiller(RATE, clock=clock)
        total = _run(filler, clock, 600, 0.995)
        behind = 600 - total / RATE
        self.assertLess(behind, 0.1)
        self.assertGreater(behind, 0.0)
        self.assertAlmostEqual(filler.filled_total / RATE, 3.0, delta=0.15)

    def test_real_time_input_gets_nothing(self) -> None:
        clock = _Clock()
        filler = RealtimeGapFiller(RATE, clock=clock)
        _run(filler, clock, 120, 1.0)
        self.assertEqual(filler.filled_total, 0)

    def test_arrival_jitter_does_not_add_silence(self) -> None:
        # 届き方の揺れ（まとめて届く）だけでは足さない
        clock = _Clock()
        filler = RealtimeGapFiller(RATE, clock=clock)
        for i in range(500):
            clock.t += 0.06 if i % 3 == 0 else 0.0  # 60 ms ごとに 3 フレームまとめて
            self.assertEqual(filler.gap_before(FRAME), 0)

    def test_a_pause_longer_than_restart_starts_over(self) -> None:
        clock = _Clock()
        filler = RealtimeGapFiller(RATE, clock=clock)
        _run(filler, clock, 5, 1.0)
        clock.t += 30.0  # マイクを止めていた
        self.assertEqual(filler.gap_before(FRAME), 0)
        # 1 秒ほどの途切れは無音で埋める（実時間からずらさない）
        clock.t += 1.0
        self.assertAlmostEqual(filler.gap_before(FRAME) / RATE, 1.0 - 0.02 - 0.05, delta=0.01)


class LocalMicTest(unittest.TestCase):
    """PC のマイク：失われた分だけを、落ち着いてから足す（input_worker の mic_gap_filler と同じ設定）。"""

    def _filler(self) -> RealtimeGapFiller:
        return RealtimeGapFiller(RATE, threshold_sec=0.03, keep_sec=0.01, settle_sec=1.0)

    def test_lost_audio_is_filled_once(self) -> None:
        filler, t, total = self._filler(), 10.0, 0
        for i in range(1000):
            t += 0.02
            if 300 <= i < 303:
                continue  # 60 ms 失われる
            total += filler.gap_before(FRAME, t) + FRAME
        self.assertAlmostEqual(filler.filled_total / RATE, 0.05, delta=0.001)
        self.assertLess(abs(20.0 - total / RATE), 0.03)

    def test_a_late_burst_adds_nothing(self) -> None:
        # 0.4 秒止まったあと、たまっていた音がまとめて届く（失われていない）
        filler, t = self._filler(), 10.0
        for i in range(600):
            t += 0.02
            late = t if not 300 <= i < 320 else 10.0 + 320 * 0.02
            self.assertEqual(filler.gap_before(FRAME, max(late, t) if i < 300 or i >= 320 else late), 0)

    def test_repeated_small_losses_do_not_add_up(self) -> None:
        # 2026-12-17 の対話のように、17〜90 ms ずつ何度も失われても、ずれは 30 ms 台で止まる
        filler, t, total, worst = self._filler(), 10.0, 0, 0.0
        for i in range(6000):
            t += 0.02
            if i % 500 in (100, 101):
                continue
            total += filler.gap_before(FRAME, t) + FRAME
            if i % 500 > 200:
                worst = max(worst, (t - 10.0) - total / RATE)
        self.assertLess(worst, 0.04)


if __name__ == "__main__":
    unittest.main()
