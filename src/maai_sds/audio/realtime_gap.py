"""マイク音声（ブラウザ・Docker へのリモートマイクと、この PC のマイク）のサンプル数を、実時間にそろえる。

ブラウザのマイクは、実時間より 0.5 % ほど少ないサンプルを渡してくる（マイクの時計と PC の時計の差や、
取りこぼし）。この PC のマイクでも、OS のバッファがあふれると音が失われ、知らせも来ないことがある
（2 分の対話で 0.2 秒失われた記録がある。2026-12-17）。入力ワーカーはサンプル数で時刻を数え、システムの声（system_audio）もユーザーの音声と
1 サンプルずつ組にして取り出すので、足りない分だけ次の 2 つがずれていく。

- 音声の時刻が時計から遅れていく（Docker で 1 分に 0.3 秒ほど。プロットの線が右端まで届かない）。
- 取り出されないシステムの声がたまり（上限 2 秒）、MaAI がシステムの発話を最大 2 秒遅れて聞く。

足りない分が一定を超えたら、その長さの無音を前に足して、サンプル数を経過時間にそろえる。
経過時間は monotonic で測る（Windows の時刻同期で壁時計が跳んでも影響しない）。
"""

from __future__ import annotations

import time
from typing import Callable


class RealtimeGapFiller:
    """届いた音声の前に足す無音のサンプル数を決める。

    - `threshold_sec` を超えて実時間より少なくなったら、`keep_sec` だけ残して足す
      （届き方の揺れで足しすぎないよう、少し遅れた状態にそろえる）。
    - `restart_sec` 以上届かなかったら（マイクを止めた・タブを閉じた）、その間は足さずに数え直す。
    - `settle_sec` を渡すと、足りない状態がその秒数続いてから足す。PC のマイクは、処理が一瞬止まっても
      音は遅れてまとめて届くので、すぐに足すと多くなりすぎる。続いた間でいちばん小さい不足だけを足す。
    """

    def __init__(
        self,
        sample_rate: int,
        *,
        threshold_sec: float = 0.1,
        keep_sec: float = 0.05,
        restart_sec: float = 2.0,
        settle_sec: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.threshold = float(threshold_sec) * self.sample_rate
        self.keep = float(keep_sec) * self.sample_rate
        self.restart_sec = float(restart_sec)
        self.settle_sec = float(settle_sec)
        self._short_since: float | None = None
        self._short_min = 0.0
        self._clock = clock
        self._t0: float | None = None
        self._last = 0.0
        self._samples = 0
        self.filled_total = 0

    def reset(self) -> None:
        self._t0 = None
        self._samples = 0
        self._short_since = None

    def gap_before(self, n_new: int, now: float | None = None) -> int:
        """`n_new` サンプルが届いたとき、その前に足す無音のサンプル数。`now` は届いた時刻（省けば今）。"""
        n_new = max(0, int(n_new))
        if now is None:
            now = self._clock()
        if self._t0 is None or now - self._last > self.restart_sec:
            # 最初・久しぶりの音声：この塊の終わりを今として数え始める
            self._t0 = now - n_new / float(self.sample_rate)
            self._samples = 0
            self._short_since = None
        self._last = now
        expected = (now - self._t0) * self.sample_rate
        deficit = expected - (self._samples + n_new)
        if deficit <= self.threshold:
            self._short_since = None
            fill = 0
        elif self._short_since is None and self.settle_sec > 0.0:
            self._short_since, self._short_min = now, deficit
            fill = 0
        else:
            if self.settle_sec > 0.0:
                self._short_min = min(self._short_min, deficit)
                deficit = self._short_min if now - float(self._short_since or 0.0) >= self.settle_sec else 0.0
            fill = max(0, int(deficit - self.keep))
            if fill:
                self._short_since = None
        self._samples += fill + n_new
        self.filled_total += fill
        return fill
