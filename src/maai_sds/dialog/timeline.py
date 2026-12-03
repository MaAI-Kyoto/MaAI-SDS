"""対話の時系列の記録と、動画編集用の書き出し。

音声対話か MaAI テストの間、Qt アプリが対話サーバーから受け取ったイベントを、受け取った時刻（壁時計）付きで
``logs/timeline/timeline_<日時>.jsonl`` に残す（DialogTimelineRecorder）。両方が動いているときも 1 つのファイルにする。
最初の行（session_start）には MaAI ワーカーの設定・頷きの倍率・入力（マイク / WAV）を残す。
以前の MaAI テストの表出ログ（logs/maai_test_surface_*.jsonl。頷きと相槌だけ）はこれに含めた。
OBS の録画を始めた・止めた時刻と、止めたときに OBS が返す保存先も残すので、ログの時刻を録画の時間に直せる。

書き出し（``python -m maai_sds.dialog.timeline <timeline.jsonl>``）で次を作る。

- ``*.conversation.md``：会話ログ（だれが、録画の何秒に、何を言ったか）
- ``*.dialogue.srt``：ユーザーとシステムの発話の字幕
- ``*.events.srt`` / ``*.events.csv``：ターン取得・先読み・割り込み・相槌・頷きの位置（字幕トラック・マーカー用）
- ``*.turns.csv``：システムの返事ごとに「ユーザーが話し終える → ターン取得 → システムが話し始める」の時間
  （ユーザーが話している途中で話し始めたときは「重なり」とし、話し終わり→話し始めは負になる）

時刻はすべて録画の開始からの秒（録画の時刻が分からなければ、記録の最初から）。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

# 記録するイベント（音声のフレームは、発話の区間にまとめてから残す）
_KEEP_TYPES = {
    "status",
    "turn",
    "trigger_llm",
    "asr_result",
    "llm_done",
    "llm_tts_segment",
    "request_nonstream_tts",
    "request_opening_tts",
    "request_scheduled_exit_tts",
    "tts_mmd_send_complete",
    "latency",
    "request_interrupt",
    "interrupt_condition",
    "bc_trigger_visual",
    "nod_trigger_visual",
    "request_nod_motion",
    "maai_result",
    "maai_nod_result",
    "maai_bc_result",
    # 音声入力モード tts：ユーザー役の TTS で言わせた台詞（言い始め・言い終わり）
    "user_tts_started",
    "user_tts_finished",
    "user_tts_error",
}
# MaAI の結果（フレームごと）から残す値。頷きの予測（nod_range・nod_speed・nod_count_probs・nod_swing_up_prob
# など）は名前が nod_ で始まるので、それも全部残す。
_MAAI_EVENTS = ("maai_result", "maai_nod_result", "maai_bc_result")
_MAAI_KEYS = ("p_now", "p_future", "vad", "p_bins_now", "p_bins_future", "p_bc", "p_nod", "source_ts_end")
_DROP_KEYS = {"audio", "audio_peaks", "history", "messages", "_src"}


def _lighten(payload: dict[str, Any]) -> dict[str, Any]:
    """大きな値（音声・履歴・長い配列）を落とす。"""
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if key in _DROP_KEYS:
            continue
        if isinstance(value, (list, tuple)) and len(value) > 8:
            continue
        if isinstance(value, str) and len(value) > 4000:
            value = value[:4000]
        out[key] = value
    return out


class _SpeechSegmenter:
    """音声のフレームの大きさから、話している区間（始まりと終わり）を見つける。"""

    def __init__(self, threshold: float, hangover_sec: float = 0.35, min_sec: float = 0.15) -> None:
        self.threshold = float(threshold)
        self.hangover = float(hangover_sec)
        self.min_sec = float(min_sec)
        self._start: float | None = None
        self._last_loud: float | None = None

    @staticmethod
    def rms(samples: Iterable[Any]) -> float:
        values = [float(v) for v in samples]
        if not values:
            return 0.0
        peak = max(abs(v) for v in values)
        scale = 32768.0 if peak > 1.5 else 1.0  # PCM16 の整数で届いたとき
        return math.sqrt(sum((v / scale) ** 2 for v in values) / len(values))

    def feed(self, t: float, level: float) -> tuple[float, float] | None:
        """1 フレーム分。区間が終わったら (始まり, 終わり) を返す。"""
        if level >= self.threshold:
            if self._start is None:
                self._start = t
            self._last_loud = t
            return None
        if self._start is not None and self._last_loud is not None and t - self._last_loud > self.hangover:
            seg = (self._start, self._last_loud)
            self._start = None
            self._last_loud = None
            if seg[1] - seg[0] >= self.min_sec:
                return seg
        return None

    def flush(self) -> tuple[float, float] | None:
        if self._start is None or self._last_loud is None:
            return None
        seg = (self._start, self._last_loud)
        self._start = None
        self._last_loud = None
        return seg if seg[1] - seg[0] >= self.min_sec else None


class DialogTimelineRecorder:
    """音声対話の間のイベントを JSON Lines に残す（Qt アプリが持つ）。"""

    def __init__(self, folder: Path, *, clock=time.time) -> None:
        self.folder = Path(folder)
        self._clock = clock
        self._lock = threading.Lock()
        self._fh = None
        self.path: Path | None = None
        self._pending_obs: list[dict[str, Any]] = []
        self._segmenters = {
            "user": _SpeechSegmenter(threshold=0.02),
            "system": _SpeechSegmenter(threshold=0.005),
        }

    @property
    def active(self) -> bool:
        return self._fh is not None

    def start(self, meta: dict[str, Any] | None = None) -> Path:
        with self._lock:
            self._close_locked()
            self.folder.mkdir(parents=True, exist_ok=True)
            now = self._clock()
            self.path = self.folder / f"timeline_{datetime.fromtimestamp(now).strftime('%Y%m%d_%H%M%S')}.jsonl"
            self._fh = open(self.path, "a", encoding="utf-8")
            self._write_locked({"type": "session_start", "t": now, "iso": datetime.fromtimestamp(now).isoformat(), **(meta or {})})
            # 対話を始める前に OBS の録画を始めていたとき
            for item in self._pending_obs:
                self._write_locked(item)
            self._pending_obs = [item for item in self._pending_obs if item.get("type") == "obs_record_started"]
            return self.path

    def stop(self) -> None:
        with self._lock:
            if self._fh is None:
                return
            for channel, seg in self._segmenters.items():
                done = seg.flush()
                if done:
                    self._write_locked({"type": "speech_segment", "channel": channel, "t": done[1], "start": done[0], "end": done[1]})
            self._write_locked({"type": "session_stop", "t": self._clock()})
            self._close_locked()

    def mark(self, kind: str, **fields: Any) -> None:
        """記録の途中の出来事（MaAI テストや音声対話を始めた・止めたなど）を 1 行書く。"""
        with self._lock:
            if self._fh is not None:
                self._write_locked({"type": kind, "t": self._clock(), **fields})

    def note_obs(self, kind: str, **fields: Any) -> None:
        """OBS の録画を始めた（obs_record_started）・止めた（obs_record_stopped）。"""
        item = {"type": kind, "t": self._clock(), **fields}
        with self._lock:
            if kind == "obs_record_started":
                self._pending_obs = [item]
            elif kind == "obs_record_stopped":
                self._pending_obs = []
            if self._fh is not None:
                self._write_locked(item)

    def record(self, payload: dict[str, Any]) -> None:
        if self._fh is None or not isinstance(payload, dict):
            return
        event_type = str(payload.get("type", "")).strip().lower()
        now = self._clock()
        if event_type in ("audio_frame", "system_audio_frame"):
            channel = "system" if event_type == "system_audio_frame" else "user"
            level = _SpeechSegmenter.rms(payload.get("audio") or [])
            with self._lock:
                done = self._segmenters[channel].feed(now, level)
                if done and self._fh is not None:
                    self._write_locked({"type": "speech_segment", "channel": channel, "t": now, "start": done[0], "end": done[1]})
            return
        if event_type not in _KEEP_TYPES:
            return
        if event_type == "turn" and payload.get("from_orchestrator"):
            # プロット用にフレームごとに届く p_now（ターン取得ではない。値は maai_result にもある）
            return
        if event_type == "asr_result" and not payload.get("is_final"):
            return
        if event_type in _MAAI_EVENTS:
            # 頷き・相槌の結果は {"result": {...}} で届く
            source = payload.get("result") if isinstance(payload.get("result"), dict) else payload
            item = {k: v for k, v in source.items() if k in _MAAI_KEYS or k.startswith("nod_")}
            if not item:
                return
            item = {"type": event_type, "t": now, **_lighten(item)}
        else:
            item = {**_lighten(payload), "type": event_type, "t": now}
        with self._lock:
            if self._fh is not None:
                self._write_locked(item)

    def _write_locked(self, item: dict[str, Any]) -> None:
        assert self._fh is not None
        self._fh.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def _close_locked(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None


# ------------------------------------------------------------------ 書き出し

def load(path: Path) -> list[dict[str, Any]]:
    events = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and isinstance(item.get("t"), (int, float)):
            events.append(item)
    return sorted(events, key=lambda e: float(e["t"]))


_OBS_NAME = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ _](\d{2})-(\d{2})-(\d{2})")


def parse_video_start(text: str) -> float:
    """録画の開始時刻。ISO（2026-12-02T10:15:30）か、OBS のファイル名（2026-12-02 10-15-30.mp4）。"""
    m = _OBS_NAME.search(Path(text).name)
    if m:
        return datetime(*map(int, m.groups())).timestamp()
    return datetime.fromisoformat(text).timestamp()


def video_start_of(events: list[dict[str, Any]]) -> tuple[float, str]:
    for e in events:
        if e.get("type") == "obs_record_started":
            return float(e["t"]), "OBS の録画を始めた時刻"
    return float(events[0]["t"]), "記録の最初（OBS の録画の時刻が記録に無い）"


def recording_end(events: list[dict[str, Any]], start: float) -> float:
    """start に始めた録画の終わり：その録画を止めた時刻か、次の録画を始めた時刻。どちらも無ければ記録の最後まで。

    OBS のファイル名の時刻は秒で切り捨てなので、start のすぐ後（2 秒以内）の録画開始は同じ録画とみなす。
    """
    for e in events:
        t = float(e["t"])
        if e.get("type") == "obs_record_stopped" and t > start:
            return t
        if e.get("type") == "obs_record_started" and t > start + 2.0:
            return t
    return math.inf


def recordings(events: list[dict[str, Any]]) -> list[float]:
    """記録にある録画の開始時刻（OBS をアプリから操作したとき）。"""
    return [float(e["t"]) for e in events if e.get("type") == "obs_record_started"]


def _fmt_clock(sec: float) -> str:
    sec = max(0.0, sec)
    m, s = divmod(sec, 60.0)
    return f"{int(m):02d}:{s:05.2f}"


def _fmt_srt(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _speech_segments(events: list[dict[str, Any]], channel: str) -> list[tuple[float, float]]:
    return [(float(e["start"]), float(e["end"])) for e in events
            if e.get("type") == "speech_segment" and e.get("channel") == channel]


def build_utterances(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """会話の発話（ユーザーとシステム）を、時刻つきで並べる。"""
    utterances: list[dict[str, Any]] = []
    for e in events:
        if e.get("type") == "asr_result" and str(e.get("text") or "").strip():
            start = e.get("segment_start_ts")
            end = e.get("segment_end_ts")
            end_t = float(end) if isinstance(end, (int, float)) else float(e["t"])
            start_t = float(start) if isinstance(start, (int, float)) else end_t - 1.0
            utterances.append({"speaker": "user", "start": start_t, "end": end_t, "text": str(e["text"]).strip()})

    system_segments = _speech_segments(events, "system")
    turn_events = [e for e in events if _is_turn_taking(e)]
    requests: list[tuple[float, dict[str, Any]]] = []
    for e in events:
        if not ((e.get("type") in ("llm_done", "request_opening_tts", "request_scheduled_exit_tts") or _is_backchannel(e))
                and str(e.get("assistant_text") or e.get("text") or "").strip()):
            continue
        t = float(e["t"])
        anchor = t
        if e.get("type") in ("llm_done", "request_scheduled_exit_tts"):
            # 返事は作り終える前から読み上げが始まる（ストリーミング）ので、その前のターン取得を起点にする
            earlier = [x for x in turn_events if float(x["t"]) <= t + 0.05 and t - float(x["t"]) < 60.0]
            if earlier:
                anchor = float(earlier[-1]["t"])
                e = {**e, "_turn": earlier[-1]}
        requests.append((anchor, e))
    requests.sort(key=lambda item: item[0])
    for i, (anchor, e) in enumerate(requests):
        text = str(e.get("assistant_text") or e.get("text") or "").strip()
        if _is_backchannel(e):
            text = f"（相槌）{text}"
        next_anchor = requests[i + 1][0] if i + 1 < len(requests) else math.inf
        # 起点から次の発話の起点までに鳴ったシステムの音声を、この発話の区間とする
        segs = [s for s in system_segments if anchor - 0.2 <= s[0] < next_anchor]
        if segs:
            start, end = segs[0][0], segs[-1][1]
        else:
            start = max(anchor, float(e["t"]) if _is_backchannel(e) else anchor)
            end = start + max(1.5, len(text) / 7.0)  # 音声が記録に無いときは文字数から見積もる
        kind = {"request_opening_tts": "opening", "request_scheduled_exit_tts": "exit"}.get(
            str(e.get("type")), "backchannel" if _is_backchannel(e) else "reply")
        turn = e.get("_turn")
        utterances.append({"speaker": "system", "start": start, "end": end, "text": text,
                           "backchannel": _is_backchannel(e), "kind": kind,
                           "turn": float(turn["t"]) if turn else None,
                           "p_now": turn.get("probability") if turn else None})
    return sorted(utterances, key=lambda u: u["start"])


def _is_turn_taking(e: dict[str, Any]) -> bool:
    """対話サーバーがターンを取った瞬間の turn。from_orchestrator の付いた turn はプロット用に
    フレームごとに届く p_now で、ターン取得ではない（以前の記録には混ざっている）。"""
    return e.get("type") == "turn" and not e.get("from_orchestrator")


def _is_backchannel(e: dict[str, Any]) -> bool:
    """MaAI の相槌（言葉は request_nonstream_tts の source=maai_backchannel で届く）。"""
    return e.get("type") == "request_nonstream_tts" and str(e.get("source") or "") == "maai_backchannel"


_EVENT_LABELS = {
    "turn": "ターン取得",
    "request_interrupt": "割り込み",
}


def _nod_detail(e: dict[str, Any]) -> str:
    """頷きの形態（回数・振れ幅・速さ・振り上げ）。"""
    parts = []
    if isinstance(e.get("count"), (int, float)):
        parts.append(f"{int(e['count'])} 回")
    if isinstance(e.get("range_rad"), (int, float)):
        parts.append(f"振れ幅 {float(e['range_rad']):.3f} rad")
    if isinstance(e.get("velocity"), (int, float)):
        parts.append(f"速さ {float(e['velocity']):.3f}")
    if e.get("use_pre_rise"):
        parts.append("振り上げあり")
    return "・".join(parts)


def build_markers(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    markers = []
    for e in events:
        kind = e.get("type")
        if kind == "trigger_llm" and e.get("prefetch"):
            markers.append({"t": float(e["t"]), "label": "先読み開始", "detail": ""})
            continue
        if _is_backchannel(e):
            markers.append({"t": float(e["t"]), "label": "相槌", "detail": str(e.get("assistant_text") or "").strip()})
            continue
        if kind == "request_nod_motion":
            markers.append({"t": float(e["t"]), "label": "頷き", "detail": _nod_detail(e)})
            continue
        label = _EVENT_LABELS.get(str(kind))
        if not label or (kind == "turn" and not _is_turn_taking(e)):
            continue
        detail = ""
        if kind == "turn" and isinstance(e.get("probability"), (int, float)):
            detail = f"p_now={float(e['probability']):.2f}"
        markers.append({"t": float(e["t"]), "label": label, "detail": detail})
    return markers


# 頷きごとの表（*.nods.csv）の列：記録の名前と見出し
_NOD_COLUMNS = (
    ("count", "回数"),
    ("range_rad", "振れ幅（rad）"),
    ("velocity", "速さ"),
    ("use_pre_rise", "振り上げ"),
    ("chart_raw_range", "モデルの振れ幅"),
    ("chart_raw_speed", "モデルの速さ"),
    ("chart_swing_up_prob", "振り上げの確率"),
    ("chart_p_nod", "p_nod"),
    ("scale", "振れ幅の倍率"),
    ("speed_scale", "速さの倍率"),
    ("buffer_frames", "使ったフレーム数"),
)


def _cell(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (list, tuple)):
        return "/".join(_cell(v) for v in value)
    return "" if value is None else str(value)


def build_turns(events: list[dict[str, Any]], utterances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """システムの返事（と終了時の発話）ごとに、ユーザーが話し終えてから、ターン取得・システムが話し始めるまで。

    ユーザーの話し終わりは、返事の前にユーザーが話し始めた最後の区間の終わり（音声の大きさから。無ければ ASR の区間）。
    その区間がシステムの話し始めより後まで続いていたら「重なり」（話し終わり→話し始めは負）。
    """
    user_segments = _speech_segments(events, "user") or [
        (u["start"], u["end"]) for u in utterances if u["speaker"] == "user"]
    user_segments.sort()
    turns = []
    prev_end = -math.inf
    for u in utterances:
        if u["speaker"] != "system" or u.get("backchannel"):
            continue
        if u.get("kind") == "opening":
            prev_end = u["end"]
            continue
        start = u["start"]
        heard = [seg for seg in user_segments if seg[0] < start - 0.05 and seg[1] >= prev_end - 0.5]
        user_end = heard[-1][1] if heard else None
        turn = u.get("turn")
        turns.append({
            "kind": u.get("kind") or "reply",
            "text": u["text"],
            "turn": turn,
            "p_now": u.get("p_now"),
            "user_end": user_end,
            "system_start": start,
            "user_end_to_turn": (turn - user_end) if (turn is not None and user_end is not None) else None,
            "turn_to_system": (start - turn) if turn is not None else None,
            "user_end_to_system": (start - user_end) if user_end is not None else None,
            "overlap": user_end is not None and user_end > start,
        })
        prev_end = u["end"]
    return turns


def export(path: Path, *, video_start: float | None = None, offset: float = 0.0, out_dir: Path | None = None) -> dict[str, Path]:
    events = load(path)
    if not events:
        raise ValueError(f"記録が空です：{path}")
    if video_start is None:
        base, base_note = video_start_of(events)
    else:
        base, base_note = video_start, "指定した録画の開始時刻"
    # 1 つの記録に録画がいくつも入っていることがあるので、この録画の間のことだけを書き出す
    # （前の録画の会話が 00:00 に並んだり、応答の間の中央値に混ざったりしないように）
    if video_start is not None or recordings(events):
        end = recording_end(events, base)
        events = [e for e in events if base <= float(e["t"]) <= end]
        if not events:
            raise ValueError(f"録画の間（{datetime.fromtimestamp(base).isoformat(timespec='seconds')} から）の記録がありません：{path}")
    base -= offset
    out_dir = Path(out_dir) if out_dir else Path(path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(path).stem
    rel = lambda t: float(t) - base  # noqa: E731

    utterances = build_utterances(events)
    markers = build_markers(events)
    turns = build_turns(events, utterances)
    outputs: dict[str, Path] = {}

    obs_path = next((e.get("output_path") for e in events if e.get("type") == "obs_record_stopped" and e.get("output_path")), "")
    md = [f"# 会話ログ（{Path(path).name}）", "",
          f"- 時刻の起点：{base_note}（{datetime.fromtimestamp(base).isoformat(timespec='milliseconds')}）"]
    if obs_path:
        md.append(f"- 録画：{obs_path}")
    gaps = sorted(t["user_end_to_system"] for t in turns if t["user_end_to_system"] is not None and not t["overlap"])
    if gaps:
        overlaps = sum(1 for t in turns if t["overlap"])
        md.append(f"- 応答の間（ユーザーの話し終わり→システムの話し始め）：中央値 {gaps[len(gaps) // 2]:.2f} 秒"
                  f"（{len(gaps)} 回。ユーザーの話の途中で話し始めた重なりが {overlaps} 回。詳しくは turns.csv）")
    md += ["", "| 時刻 | 話し手 | 発話 |", "|---|---|---|"]
    for u in utterances:
        who = "ユーザー" if u["speaker"] == "user" else "システム"
        md.append(f"| {_fmt_clock(rel(u['start']))} | {who} | {u['text'].replace('|', '｜')} |")
    outputs["conversation"] = out_dir / f"{stem}.conversation.md"
    outputs["conversation"].write_text("\n".join(md) + "\n", encoding="utf-8")

    srt = []
    for i, u in enumerate(utterances, 1):
        who = "ユーザー" if u["speaker"] == "user" else "システム"
        start, end = rel(u["start"]), max(rel(u["end"]), rel(u["start"]) + 0.6)
        srt += [str(i), f"{_fmt_srt(start)} --> {_fmt_srt(end)}", f"{who}：{u['text']}", ""]
    outputs["dialogue_srt"] = out_dir / f"{stem}.dialogue.srt"
    outputs["dialogue_srt"].write_text("\n".join(srt), encoding="utf-8")

    srt = []
    for i, m in enumerate(markers, 1):
        start = rel(m["t"])
        text = m["label"] + (f"（{m['detail']}）" if m["detail"] else "")
        srt += [str(i), f"{_fmt_srt(start)} --> {_fmt_srt(start + 1.0)}", text, ""]
    outputs["events_srt"] = out_dir / f"{stem}.events.srt"
    outputs["events_srt"].write_text("\n".join(srt), encoding="utf-8")

    outputs["events_csv"] = out_dir / f"{stem}.events.csv"
    with open(outputs["events_csv"], "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["秒", "時刻", "種類", "詳細"])
        for m in markers:
            w.writerow([f"{rel(m['t']):.3f}", _fmt_clock(rel(m["t"])), m["label"], m["detail"]])

    outputs["turns_csv"] = out_dir / f"{stem}.turns.csv"
    with open(outputs["turns_csv"], "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["システムの話し始め（秒）", "時刻", "種類", "ユーザーの話し終わり（秒）", "ターン取得（秒）", "p_now",
                    "話し終わり→ターン取得（秒）", "ターン取得→話し始め（秒）", "話し終わり→話し始め（秒）", "重なり", "発話"])
        fmt = lambda v: "" if v is None else f"{v:.3f}"  # noqa: E731
        for t in turns:
            w.writerow([
                fmt(rel(t["system_start"])),
                _fmt_clock(rel(t["system_start"])),
                "終了時の発話" if t["kind"] == "exit" else "返事",
                "" if t["user_end"] is None else fmt(rel(t["user_end"])),
                "" if t["turn"] is None else fmt(rel(t["turn"])),
                "" if t["p_now"] is None else f"{float(t['p_now']):.2f}",
                fmt(t["user_end_to_turn"]), fmt(t["turn_to_system"]), fmt(t["user_end_to_system"]),
                "1" if t["overlap"] else "",
                t["text"],
            ])

    # 頷きごとの形態（モデルの予測と、動きに使った値）
    outputs["nods_csv"] = out_dir / f"{stem}.nods.csv"
    with open(outputs["nods_csv"], "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["秒", "時刻"] + [label for _key, label in _NOD_COLUMNS])
        for e in events:
            if e.get("type") == "request_nod_motion":
                w.writerow([f"{rel(e['t']):.3f}", _fmt_clock(rel(e["t"]))] + [_cell(e.get(key)) for key, _label in _NOD_COLUMNS])

    # MaAI のフレームごとの予測（グラフを描き直すとき用）。列は記録にある値の和
    frames = [e for e in events if e.get("type") in _MAAI_EVENTS]
    columns: list[str] = []
    for e in frames:
        for key in e:
            if key not in ("type", "t") and key not in columns:
                columns.append(key)
    outputs["maai_csv"] = out_dir / f"{stem}.maai.csv"
    with open(outputs["maai_csv"], "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["秒", "種類"] + columns)
        for e in frames:
            w.writerow([f"{rel(e['t']):.3f}", e["type"]] + [_cell(e.get(key)) for key in columns])
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="対話の時系列の記録から、会話ログ・字幕・マーカーを作る（動画編集用）")
    parser.add_argument("timeline", help="logs/timeline/timeline_*.jsonl")
    parser.add_argument("--video-start", default="", help="録画の開始時刻（ISO か OBS のファイル名）。その録画の間だけを書き出す。省略すると記録の最初の録画")
    parser.add_argument("--offset", type=float, default=0.0, help="字幕を遅らせる秒（録画より字幕が早いときに正の値）")
    parser.add_argument("--out", default="", help="書き出し先のフォルダー（省略すると記録と同じ場所）")
    args = parser.parse_args(argv)
    video_start = parse_video_start(args.video_start) if args.video_start else None
    starts = recordings(load(Path(args.timeline)))
    if video_start is None and len(starts) > 1:
        print(f"この記録には録画が {len(starts)} 本あります。最初の録画の分だけを書き出します。ほかの録画は --video-start で選んでください：")
        for t in starts:
            print(f"  --video-start \"{datetime.fromtimestamp(t).strftime('%Y-%m-%d %H-%M-%S')}\"")
    outputs = export(Path(args.timeline), video_start=video_start, offset=args.offset, out_dir=Path(args.out) if args.out else None)
    for name, p in outputs.items():
        print(f"{name}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
