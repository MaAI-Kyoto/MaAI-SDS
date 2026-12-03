"""ユーザー役の台本（音声入力モード tts）。台詞を、きっかけと待つ秒に合わせて順に言わせる。

台本はテキストファイルで、1 行に 1 台詞を「きっかけ  待つ秒  台詞」の順に空白で区切って書く。
`#` から後ろと空行は読み飛ばす。

    # きっかけ        待つ秒  台詞
    開始              1.0   こんにちは
    システム終了       0.8   ラーメンが好きなんです
    システム開始       1.0   あっそれよりも、おすすめの店ある？
    前の台詞の後       2.0   うん

きっかけ:
- 開始：台本を始めたとき
- システム開始：システムが話し始めたとき（返事・開始時と終了時の発話。相槌は含まない）
- システム終了：システムが話し終えたとき（言い終えた・割り込みで止めた）
- 前の台詞の後：直前のユーザーの台詞を言い終えたとき

上から順に進める。ある行は、前の行の台詞を言わせた（流し始めた）あとに待ち受けを始め、
それより前に来たきっかけは数えない。きっかけが来たら待つ秒だけ待って言わせる。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

TRIGGER_START = "start"
TRIGGER_SYSTEM_START = "system_start"
TRIGGER_SYSTEM_END = "system_end"
TRIGGER_AFTER_PREV = "after_prev"

# 台本に書く言葉 → きっかけ（英語の名前でも書ける）
TRIGGER_WORDS: dict[str, str] = {
    "開始": TRIGGER_START,
    "システム開始": TRIGGER_SYSTEM_START,
    "システム終了": TRIGGER_SYSTEM_END,
    "前の台詞の後": TRIGGER_AFTER_PREV,
    TRIGGER_START: TRIGGER_START,
    TRIGGER_SYSTEM_START: TRIGGER_SYSTEM_START,
    TRIGGER_SYSTEM_END: TRIGGER_SYSTEM_END,
    TRIGGER_AFTER_PREV: TRIGGER_AFTER_PREV,
}
_TRIGGER_LABELS = {
    TRIGGER_START: "開始",
    TRIGGER_SYSTEM_START: "システム開始",
    TRIGGER_SYSTEM_END: "システム終了",
    TRIGGER_AFTER_PREV: "前の台詞の後",
}


@dataclass(frozen=True)
class ScriptLine:
    trigger: str
    delay_sec: float
    text: str
    line_no: int


def parse_script(text: str) -> list[ScriptLine]:
    """台本の文字列を読む。書き方が違う行があれば ValueError（何行目かを添える）。"""
    lines: list[ScriptLine] = []
    for no, raw in enumerate(str(text or "").splitlines(), 1):
        body = raw.split("#", 1)[0].strip()
        if not body:
            continue
        parts = body.split(None, 2)
        if len(parts) < 3:
            raise ValueError(f"台本の {no} 行目：「きっかけ  待つ秒  台詞」の 3 つを書いてください：{raw.strip()}")
        word, delay_text, line_text = parts
        trigger = TRIGGER_WORDS.get(word)
        if trigger is None:
            names = "・".join(_TRIGGER_LABELS.values())
            raise ValueError(f"台本の {no} 行目：きっかけ「{word}」はありません（{names} のどれか）")
        try:
            delay = float(delay_text)
        except ValueError:
            raise ValueError(f"台本の {no} 行目：待つ秒「{delay_text}」が数ではありません") from None
        if delay < 0:
            raise ValueError(f"台本の {no} 行目：待つ秒は 0 以上にしてください")
        lines.append(ScriptLine(trigger, delay, line_text.strip(), no))
    if not lines:
        raise ValueError("台本に台詞がありません")
    return lines


class UserTtsScriptRunner:
    """台本を上から進める。tick() を短い間隔で呼び、きっかけは on_trigger() で知らせる。"""

    def __init__(
        self,
        lines: list[ScriptLine],
        say: Callable[[str], None],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lines = list(lines)
        self._say = say
        self._clock = clock
        self._index = 0
        self._due: float | None = None
        self.running = False

    @property
    def finished(self) -> bool:
        return self._index >= len(self._lines)

    def start(self) -> None:
        self._index = 0
        self._due = None
        self.running = bool(self._lines)
        self._arm()

    def stop(self) -> None:
        self.running = False
        self._due = None

    def _arm(self) -> None:
        """いまの行の待ち受けを始める。きっかけが「開始」ならすぐ数え始める。"""
        self._due = None
        if self.running and not self.finished and self._lines[self._index].trigger == TRIGGER_START:
            self._due = self._clock() + self._lines[self._index].delay_sec

    def on_trigger(self, trigger: str) -> None:
        if not self.running or self.finished or self._due is not None:
            return
        line = self._lines[self._index]
        if line.trigger == trigger:
            self._due = self._clock() + line.delay_sec

    def tick(self) -> None:
        if not self.running or self.finished or self._due is None:
            return
        if self._clock() < self._due:
            return
        line = self._lines[self._index]
        self._index += 1
        self._say(line.text)
        if self.finished:
            self.running = False
            self._due = None
            return
        self._arm()

    def status(self) -> str:
        """画面に出す一言（何行目で何を待っているか）。"""
        total = len(self._lines)
        if self.finished:
            return f"台本：{total} 行すべて言い終えました"
        if not self.running:
            return f"台本：止めています（{self._index}/{total} 行）"
        line = self._lines[self._index]
        if self._due is None:
            wait = f"「{_TRIGGER_LABELS[line.trigger]}」を待っています"
        else:
            left = max(0.0, self._due - self._clock())
            wait = f"あと {left:.1f} 秒"
        return f"台本：{self._index + 1}/{total} 行目（{wait}）：{line.text}"
