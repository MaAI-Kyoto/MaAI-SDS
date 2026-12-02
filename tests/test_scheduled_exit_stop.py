"""時間で終わる対話（scheduled_exit）の止め方。

- 終了時の発話は audio_output へ渡し終えた時点ではまだ鳴っている（前の発話の後ろに並ぶこともある）。
  そこで止めると停止の interrupt で発話が途中で切れたので、audio_output が鳴らし終えた知らせで止める。
- 対話サーバーが自分で止めるので、開始前から動いていた ASR / MaAI を残すかどうかは開始時に覚えておく
  （以前は止めていて、一括起動したあとでも対話が終わると ASR と MaAI が止まった）。
- Qt は停止ボタンを経由しない停止でも、録画の停止・時系列の保存をする。
- 開始の発話も同じ。渡し終えた時点で tts_done を出すと、鳴っているうちに割り込み・ASR の記録を
  止める守り（opening_tts_pending）が外れていた。
"""

from __future__ import annotations

import queue
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from maai_sds.dialog import runtime as runtime_mod  # noqa: E402
from maai_sds.dialog.runtime import VoiceDialogRuntime  # noqa: E402
from maai_sds.gui.orchestrator_events import OrchestratorEventMixin  # noqa: E402

_AUDIO_SEC = 0.6


def _make_runtime() -> tuple[VoiceDialogRuntime, queue.Queue]:
    q: queue.Queue = queue.Queue()
    router = MagicMock()
    # 非ストリームのエンジン：合成した音声（16kHz / 16bit, ビッグエンディアン）を一度に返す
    router.synthesize_l16be.return_value = (b"\x10\x00" * int(16000 * _AUDIO_SEC), None)
    rt = VoiceDialogRuntime(
        emit=lambda ev: None,
        event_queue=q,
        supervisor=MagicMock(),
        mmd=MagicMock(),
        audio_input_server=MagicMock(),
        asr_audio_server=MagicMock(),
        asr_compare_audio_server=MagicMock(),
        maai_audio_server=MagicMock(),
    )
    rt._tts_router = router
    rt._llm_settings["tts_engine"] = "dummy"
    rt._orchestrator = MagicMock()
    rt.fire_tts_done_safe = lambda playback_aborted=False: None
    return rt, q


def _drain(q: queue.Queue) -> list[str]:
    out = []
    while True:
        try:
            out.append(str(q.get_nowait().get("type")))
        except queue.Empty:
            return out


class ExitSpeechPlaysToTheEnd(unittest.TestCase):
    def _say_exit(self, rt: VoiceDialogRuntime) -> None:
        rt.as_orchestrator_callbacks()["on_request_scheduled_exit_tts"]("時間になりました。")
        deadline = time.time() + 2.0
        while not rt._tts_router.enqueue_break.called and time.time() < deadline:
            time.sleep(0.01)

    def _wait_for_stop(self, q: queue.Queue, within: float) -> bool:
        deadline = time.time() + within
        while time.time() < deadline:
            if "stop_voice_dialog" in _drain(q):
                return True
            time.sleep(0.02)
        return False

    def test_marks_the_end_of_the_exit_speech(self) -> None:
        rt, _q = _make_runtime()
        self._say_exit(rt)
        payload = rt._tts_router.enqueue_break.call_args.args[0]
        self.assertEqual(payload["type"], "tts_play_break")
        self.assertEqual(payload["complete_kind"], "nonstream_played")
        self.assertEqual(payload["generation"], rt._played_gen)

    def test_stops_when_audio_output_has_played_it(self) -> None:
        rt, q = _make_runtime()
        with patch.object(runtime_mod, "_EXIT_SPEECH_TAIL_SEC", 0.05):
            self._say_exit(rt)
            time.sleep(0.1)  # 渡し終えただけでは止めない
            self.assertNotIn("stop_voice_dialog", _drain(q))
            rt.on_mmd_send_complete({"type": "tts_mmd_send_complete", "complete_kind": "nonstream_played",
                                     "generation": rt._played_gen, "burst_compensation_ms": 100})
            self.assertFalse(self._wait_for_stop(q, 0.1))  # バースト分 + 余裕はまだ鳴っている
            self.assertTrue(self._wait_for_stop(q, 1.0))

    def test_ignores_the_mark_of_an_older_exit_speech(self) -> None:
        rt, q = _make_runtime()
        with patch.object(runtime_mod, "_EXIT_SPEECH_TAIL_SEC", 0.0):
            self._say_exit(rt)
            rt.on_mmd_send_complete({"complete_kind": "nonstream_played",
                                     "generation": rt._played_gen - 1, "burst_compensation_ms": 0})
            self.assertFalse(self._wait_for_stop(q, 0.3))

    def test_falls_back_to_the_estimate_without_the_mark(self) -> None:
        rt, q = _make_runtime()
        with patch.object(runtime_mod, "_PLAYED_FALLBACK_SEC", 0.1):
            self._say_exit(rt)
            self.assertFalse(self._wait_for_stop(q, 0.2))
            self.assertTrue(self._wait_for_stop(q, _AUDIO_SEC + 1.0))

    def test_manual_stop_cancels_the_pending_exit_stop(self) -> None:
        rt, q = _make_runtime()
        rt._ensure_vd_lifecycle_worker = lambda: None
        with patch.object(runtime_mod, "_PLAYED_FALLBACK_SEC", 0.1),              patch.object(runtime_mod, "_EXIT_SPEECH_TAIL_SEC", 0.0):
            self._say_exit(rt)
            rt.handle_stop_voice_dialog({})
            rt.on_mmd_send_complete({"complete_kind": "nonstream_played",
                                     "generation": rt._played_gen, "burst_compensation_ms": 0})
            time.sleep(_AUDIO_SEC + 0.4)
        self.assertNotIn("stop_voice_dialog", _drain(q))

    def test_playout_estimate_follows_the_audio_length(self) -> None:
        rt, _q = _make_runtime()
        done: list[bool] = []
        rt.speak_nonstream_async("こんにちは", source="scheduled_exit", on_done=done.append, ignore_user_vad=True)
        deadline = time.time() + 2.0
        while not done and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(done, [False])
        remaining = rt.nonstream_playout_remaining("scheduled_exit")
        self.assertGreater(remaining, _AUDIO_SEC - 0.3)
        self.assertLessEqual(remaining, _AUDIO_SEC + 0.05)
        self.assertEqual(rt.nonstream_playout_remaining("other"), 0.0)


class OpeningSpeechGuardLastsUntilPlayed(unittest.TestCase):
    def _say_opening(self, rt: VoiceDialogRuntime) -> list[bool]:
        done: list[bool] = []
        rt.fire_tts_done_safe = lambda playback_aborted=False: done.append(bool(playback_aborted))
        rt.as_orchestrator_callbacks()["on_request_opening_tts"]("こんにちは！")
        deadline = time.time() + 2.0
        while not rt._tts_router.enqueue_break.called and time.time() < deadline:
            time.sleep(0.01)
        return done

    def test_tts_done_waits_for_the_played_report(self) -> None:
        rt, _q = _make_runtime()
        with patch.object(runtime_mod, "_OPENING_TAIL_SEC", 0.0):
            done = self._say_opening(rt)
            time.sleep(0.1)
            self.assertEqual(done, [])  # 渡し終えただけ。まだ鳴っている
            payload = rt._tts_router.enqueue_break.call_args.args[0]
            rt.on_mmd_send_complete({"complete_kind": payload["complete_kind"],
                                     "generation": payload["generation"], "burst_compensation_ms": 0})
            self.assertEqual(done, [False])
            # 2 回目の知らせや見込みの時刻では、もう出さない
            rt.on_mmd_send_complete({"complete_kind": payload["complete_kind"],
                                     "generation": payload["generation"], "burst_compensation_ms": 0})
            self.assertEqual(done, [False])

    def test_stopping_drops_the_wait(self) -> None:
        rt, _q = _make_runtime()
        rt._ensure_vd_lifecycle_worker = lambda: None
        with patch.object(runtime_mod, "_PLAYED_FALLBACK_SEC", 0.05):
            done = self._say_opening(rt)
            rt.handle_stop_voice_dialog({})
            time.sleep(_AUDIO_SEC + 0.3)
        self.assertEqual(done, [])  # 次の対話の開始の発話の最中に、前の tts_done が届かない


class ModulesStartedBeforeTheDialogSurvive(unittest.TestCase):
    def _stop_and_run_worker_job(self, rt: VoiceDialogRuntime, payload: dict) -> None:
        rt._ensure_vd_lifecycle_worker = lambda: None
        rt.handle_stop_voice_dialog(payload)
        job = None
        while True:
            try:
                job = rt._vd_lifecycle_queue.get_nowait()
            except queue.Empty:
                break
        assert job is not None
        job()

    def test_server_initiated_stop_keeps_what_was_running(self) -> None:
        rt, _q = _make_runtime()
        rt._ensure_vd_lifecycle_worker = lambda: None
        rt.handle_start_voice_dialog({}, keep_asr=True, keep_maai=True)
        self._stop_and_run_worker_job(rt, {})  # scheduled_exit の停止は keep_* を付けない
        rt._supervisor.stop_voice_dialog_workers.assert_called_once_with(keep_maai=True, keep_asr=True)

    def test_dialog_started_modules_are_stopped(self) -> None:
        rt, _q = _make_runtime()
        rt._ensure_vd_lifecycle_worker = lambda: None
        rt.handle_start_voice_dialog({})
        self._stop_and_run_worker_job(rt, {})
        rt._supervisor.stop_voice_dialog_workers.assert_called_once_with(keep_maai=False, keep_asr=False)

    def test_explicit_keep_flags_win(self) -> None:
        rt, _q = _make_runtime()
        rt._ensure_vd_lifecycle_worker = lambda: None
        rt.handle_start_voice_dialog({}, keep_asr=True, keep_maai=True)
        self._stop_and_run_worker_job(rt, {"keep_asr": False, "keep_maai": True})
        rt._supervisor.stop_voice_dialog_workers.assert_called_once_with(keep_maai=True, keep_asr=False)

    def test_worker_passes_keep_flags_from_the_start_command(self) -> None:
        from maai_sds.dialog import worker

        src = Path(worker.__file__).read_text(encoding="utf-8")
        self.assertIn('keep_asr=bool(p.get("keep_asr"))', src)


class _FakeController(OrchestratorEventMixin):
    def __init__(self, active: bool) -> None:
        self._voice_dialog_active = active
        self._voice_dialog_starting = False
        self.voice_dialog_status_label = SimpleNamespace(setText=lambda _t: None)
        self.process_output_signal = SimpleNamespace(emit=lambda _m: None)
        self.finished = 0

    def _finish_voice_dialog_stop(self) -> None:
        self.finished += 1
        self._voice_dialog_active = False

    def _set_voice_dialog_controls_state(self) -> None:
        pass


class QtCleansUpAfterServerInitiatedStop(unittest.TestCase):
    def _status(self, ctl: _FakeController, state: str) -> None:
        ctl._orch_ev_status({"type": "status", "state": state, "message": "音声対話：停止中…"}, "status")

    def test_stop_from_the_server_releases_recording_and_timeline(self) -> None:
        ctl = _FakeController(active=True)
        self._status(ctl, "stopping")
        self.assertEqual(ctl.finished, 1)

    def test_stop_button_does_not_clean_up_twice(self) -> None:
        ctl = _FakeController(active=False)  # _stop_voice_dialog が先に active を下ろしている
        self._status(ctl, "stopping")
        self.assertEqual(ctl.finished, 0)


if __name__ == "__main__":
    unittest.main()
