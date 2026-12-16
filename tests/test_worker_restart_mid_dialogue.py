"""対話中にワーカーを止めたとき、処理中だった要求を待ち続けないこと。

TTS を合成の最中に入れ直すと、止めたワーカーの応答を時間切れ（Irodori は 180 秒）まで待ち、その間の返事が
すべて無音になっていた（2026-12-17 に本物のワーカーで再現）。
"""

from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import MagicMock

from maai_sds.ipc.orchestrator_supervisor import OrchestratorSupervisor
from maai_sds.tts.routing import TtsRouter

from test_llm_watchdog import _cleanup_runtime, _dispatch, _make_runtime


class TtsWorkerStopTest(unittest.TestCase):
    def _router(self) -> TtsRouter:
        supervisor = MagicMock()
        supervisor.send_tts.return_value = True
        return TtsRouter(emit=lambda _p: None, supervisor=supervisor, vd_state={})

    def _synthesize_then(self, engine: str, event: dict) -> tuple[threading.Thread, list[str], TtsRouter]:
        router, errors = self._router(), []

        def run() -> None:
            try:
                router.synthesize_l16be(engine, {}, "こんにちは", on_chunk=lambda *_a: None)
            except RuntimeError as ex:
                errors.append(str(ex))

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        deadline = time.time() + 2.0
        while not router._pending and time.time() < deadline:
            time.sleep(0.005)
        router.complete_from_event(event)
        thread.join(timeout=1.0)
        return thread, errors, router

    def test_waiting_synthesis_fails_at_once(self) -> None:
        for kind in ("worker_stopped", "worker_disconnected"):
            with self.subTest(kind=kind):
                thread, errors, _router = self._synthesize_then("Irodori-v4", {"type": kind, "worker": "TTS"})
                self.assertFalse(thread.is_alive())
                self.assertEqual(errors, ["TTS ワーカーが止まりました。"])

    def test_http_engines_keep_waiting(self) -> None:
        thread, errors, router = self._synthesize_then("VOICEVOX", {"type": "worker_stopped", "worker": "TTS"})
        self.assertTrue(thread.is_alive())
        router.complete_from_event({"type": "done", "request_id": next(iter(router._pending))})
        thread.join(timeout=1.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])


class SupervisorTellsAboutTheStopTest(unittest.TestCase):
    def test_stopping_llm_or_tts_is_reported_once(self) -> None:
        events: list[dict] = []
        supervisor = OrchestratorSupervisor(on_llm_event=events.append, on_tts_event=events.append)
        supervisor.llm, supervisor.tts = MagicMock(), MagicMock()
        supervisor._llm_ipc, supervisor._tts_ipc = MagicMock(), MagicMock()
        for module in ("llm", "tts", "llm", "tts"):
            supervisor.stop_module(module)
        self.assertEqual([(e["type"], e["worker"]) for e in events], [("worker_stopped", "LLM"), ("worker_stopped", "TTS")])


class LlmWorkerStopTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rt, self.emitted = _make_runtime(20.0)
        self.addCleanup(_cleanup_runtime, self.rt)

    def test_the_turn_is_released_at_once(self) -> None:
        _dispatch(self.rt)
        self.rt.handle_llm_worker_event({"type": "worker_stopped", "stopped_at": time.monotonic()})
        self.rt._orchestrator.on_llm_finished.assert_called_once()
        self.assertFalse(self.rt._orchestrator.on_llm_finished.call_args.kwargs["ok"])
        self.assertEqual(self.rt._llm_pending, {})

    def test_a_prefetch_is_marked_as_failed(self) -> None:
        _dispatch(self.rt, prefetch=True)
        self.rt.handle_llm_worker_event({"type": "worker_disconnected", "worker": "LLM"})
        self.rt._orchestrator.mark_prefetch_failed.assert_called_once()

    def test_requests_to_the_new_worker_are_kept(self) -> None:
        stopped_at = time.monotonic() - 0.5
        request_id = _dispatch(self.rt)
        self.rt.handle_llm_worker_event({"type": "worker_stopped", "stopped_at": stopped_at})
        self.assertIn(request_id, self.rt._llm_pending)


class AudioOutputRestartTest(unittest.TestCase):
    def test_a_reply_waiting_for_its_end_is_closed(self) -> None:
        rt, _emitted = _make_runtime(20.0)
        rt._orch_vd_tts_state["tail_pending"] = True
        rt.handle_audio_output_restarted()
        rt._orchestrator.on_tts_done.assert_called_once_with(playback_aborted=True)
        rt.handle_audio_output_restarted()  # 待っていなければ何もしない
        rt._orchestrator.on_tts_done.assert_called_once()


if __name__ == "__main__":
    unittest.main()
