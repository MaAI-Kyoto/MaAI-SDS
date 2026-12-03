"""ユーザー役の TTS の声を、音声入力の実時間のブロックへ並べる（音声入力モード tts）。

音声入力モード tts では、マイクの代わりにこの声をユーザーの声として ASR と MaAI へ流す。
台詞が無い間は無音のブロックを返すので、マイクと同じく途切れずに実時間で流れ続ける。
台詞の最初のブロックを出したとき・最後のブロックを出したときを知らせる（対話の記録と台本の進行用）。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class _Utterance:
    uid: str
    text: str
    audio: np.ndarray
    pos: int = 0


class UserTtsFeed:
    """読み上げた台詞を順に並べ、block 個ずつ取り出す。台詞が無ければ無音。"""

    def __init__(self, block: int) -> None:
        self._block = max(1, int(block))
        self._queue: list[_Utterance] = []
        self._lock = threading.Lock()

    def add(self, uid: str, text: str, audio_f32: np.ndarray) -> None:
        audio = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if audio.size <= 0:
            return
        with self._lock:
            self._queue.append(_Utterance(str(uid), str(text), audio))

    def clear(self) -> None:
        with self._lock:
            self._queue.clear()

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._queue)

    def take_block(self) -> tuple[np.ndarray, list[tuple[str, str, str]]]:
        """(ブロック, 知らせ)。知らせは ("started" | "finished", uid, text) の並び。

        1 つの台詞が終わったら、同じブロックの残りに次の台詞を続けて詰める（台詞の間に余計な無音を入れない）。
        """
        out = np.zeros(self._block, dtype=np.float32)
        notes: list[tuple[str, str, str]] = []
        filled = 0
        with self._lock:
            while filled < self._block and self._queue:
                utt = self._queue[0]
                if utt.pos == 0:
                    notes.append(("started", utt.uid, utt.text))
                n = min(self._block - filled, utt.audio.size - utt.pos)
                out[filled : filled + n] = utt.audio[utt.pos : utt.pos + n]
                utt.pos += n
                filled += n
                if utt.pos >= utt.audio.size:
                    notes.append(("finished", utt.uid, utt.text))
                    self._queue.pop(0)
        return out, notes
