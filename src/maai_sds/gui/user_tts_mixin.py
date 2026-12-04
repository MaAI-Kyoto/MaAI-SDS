"""音声入力モード tts（ユーザー役の TTS）の操作：台詞を送る・台本を進める。

台詞は音声入力のワーカーへ `user_tts_say:<JSON>` で送り、ワーカーがユーザー役の TTS で読み上げて、
マイクの代わりにユーザーの声として ASR と MaAI へ流す（audio/input_worker.py）。
台本のきっかけ（システムが話し始めた・話し終えた・前の台詞を言い終えた）は、対話サーバーから届く
イベントで知る（_user_tts_on_orchestrator_event）。
"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

from ..dialog.user_tts_script import (
    TRIGGER_AFTER_PREV,
    TRIGGER_SYSTEM_END,
    TRIGGER_SYSTEM_START,
    UserTtsScriptRunner,
    parse_script,
)


def user_tts_trigger_of(payload: dict) -> str | None:
    """対話サーバーのイベントが台本のどのきっかけに当たるか（当たらなければ None）。

    - システム開始：返事（開始・終了時の発話を含む）の最初の音が出た（latency kind=tts に値がある）。相槌は出ない
    - システム終了：返事を送り終えた（tts_mmd_send_complete の segment 以外）か、割り込みで止めた
    - 前の台詞の後：ユーザー役の台詞を流し終えた
    """
    kind = str(payload.get("type", "")).strip().lower()
    if kind == "latency":
        sub = str(payload.get("kind", "")).strip().lower()
        if sub == "tts" and payload.get("value") is not None:
            return TRIGGER_SYSTEM_START
        if sub == "interrupt":
            return TRIGGER_SYSTEM_END
        return None
    if kind == "tts_mmd_send_complete":
        if str(payload.get("complete_kind") or "").strip().lower() == "segment":
            return None
        return TRIGGER_SYSTEM_END
    if kind == "user_tts_finished":
        return TRIGGER_AFTER_PREV
    return None


class UserTtsMixin:
    """MMDAgentController に混ぜる。ウィジェットは gui/ui.py が作る。"""

    _user_tts_runner: UserTtsScriptRunner | None = None
    _user_tts_timer: QTimer | None = None

    def _user_tts_mode_active(self) -> bool:
        combo = getattr(self, "audio_input_mode_combo", None)
        return combo is not None and combo.currentText().strip().lower() == "tts"

    def _user_tts_set_status(self, text: str) -> None:
        label = getattr(self, "user_tts_status_label", None)
        if label is not None:
            label.setText(text)

    def _user_tts_say(self, text: str) -> bool:
        text = str(text or "").strip()
        if not text:
            return False
        if not self._user_tts_mode_active():
            self._user_tts_set_status("音声入力モードを tts にしてください")
            return False
        command = "user_tts_say:" + json.dumps({"text": text}, ensure_ascii=True)
        self._send_dialog_orchestrator_command({"type": "audio_input_send_command", "command": command})
        self.process_output_signal.emit(f"[UserTTS] 言わせる：{text}")
        return True

    def _user_tts_send_from_edit(self) -> None:
        edit = getattr(self, "user_tts_text_edit", None)
        if edit is None:
            return
        if self._user_tts_say(edit.text()):
            edit.clear()

    def _browse_user_tts_script(self) -> None:
        edit = getattr(self, "user_tts_script_path_edit", None)
        current = edit.text().strip() if edit is not None else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "台本を選択", self._picker_parent_dir(current), "Text Files (*.txt *.tsv);;All Files (*)",
        )
        if path and edit is not None:
            edit.setText(path)
            self._save_app_config()

    def _user_tts_start_script(self) -> None:
        edit = getattr(self, "user_tts_script_path_edit", None)
        path = edit.text().strip() if edit is not None else ""
        if not self._user_tts_mode_active():
            QMessageBox.warning(self, "台本", "音声入力モードを tts にしてから始めてください。")
            return
        try:
            text = Path(path).read_text(encoding="utf-8-sig")
            lines = parse_script(text)
        except FileNotFoundError:
            QMessageBox.warning(self, "台本", f"台本のファイルがありません：{path or '（未指定）'}")
            return
        except (OSError, ValueError) as ex:
            QMessageBox.warning(self, "台本", str(ex))
            return
        self._user_tts_stop_script()
        self._user_tts_runner = UserTtsScriptRunner(lines, self._user_tts_say)
        self._user_tts_runner.start()
        if self._user_tts_timer is None:
            self._user_tts_timer = QTimer(self)
            self._user_tts_timer.setInterval(50)
            self._user_tts_timer.timeout.connect(self._user_tts_tick)
        self._user_tts_timer.start()
        self.process_output_signal.emit(f"[UserTTS] 台本を始めます（{len(lines)} 行）：{path}")
        self._user_tts_tick()

    def _user_tts_stop_script(self) -> None:
        if self._user_tts_runner is not None and self._user_tts_runner.running:
            self._user_tts_runner.stop()
            self.process_output_signal.emit("[UserTTS] 台本を止めました")
        if self._user_tts_timer is not None:
            self._user_tts_timer.stop()
        if self._user_tts_runner is not None:
            self._user_tts_set_status(self._user_tts_runner.status())

    def _user_tts_tick(self) -> None:
        runner = self._user_tts_runner
        if runner is None:
            return
        runner.tick()
        self._user_tts_set_status(runner.status())
        if not runner.running and self._user_tts_timer is not None:
            self._user_tts_timer.stop()

    def _user_tts_on_orchestrator_event(self, payload: dict) -> None:
        """対話サーバーのイベントを、台本のきっかけと画面の知らせに使う。"""
        kind = str(payload.get("type", "")).strip().lower()
        if kind == "user_tts_error":
            text = str(payload.get("text", "") or "")
            self.process_output_signal.emit(
                f"[UserTTS][ERROR] {payload.get('message', '')}" + (f"（{text}）" if text else "")
            )
            self._user_tts_set_status(f"エラー：{payload.get('message', '')}")
        elif kind == "user_tts_loaded":
            note = str(payload.get("note", "") or "")
            self._user_tts_set_status(
                f"ユーザー役の TTS（{payload.get('engine', '')}）を読み込みました" + (f"。{note}" if note else "")
            )
        elif kind == "user_tts_started" and (self._user_tts_runner is None or not self._user_tts_runner.running):
            self._user_tts_set_status(f"言っています：{payload.get('text', '')}")
        runner = self._user_tts_runner
        if runner is None or not runner.running:
            return
        trigger = user_tts_trigger_of(payload)
        if trigger is not None:
            runner.on_trigger(trigger)
