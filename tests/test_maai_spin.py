"""MaAI の Mimi（ONNX Runtime）のスレッドのスピンの設定を、maai の版に合わせて渡す（maai/worker.py）。"""

from __future__ import annotations

import unittest
from unittest import mock

from maai_sds.maai import worker


class _NewMaai:
    """maai 0.2.28（22d585a）以降：mimi_onnx_allow_spinning を受け取る。"""

    def __init__(self, mode="vap", *, mimi_onnx_allow_spinning: bool = False, **kwargs):  # noqa: ANN001
        pass


class _OldMaai:
    """maai 0.2.27 まで：受け取らない（Docker の .venv の volume など、更新していない環境）。"""

    def __init__(self, mode="vap", *, mimi_onnx_cpu_intra_threads: int = 4):  # noqa: ANN001
        pass


class MaaiSpinTest(unittest.TestCase):
    def test_new_maai_gets_the_argument(self) -> None:
        with mock.patch.object(worker, "_install_ort_spin_control") as fallback:
            self.assertEqual(worker._maai_spin_kwargs(_NewMaai, False), {"mimi_onnx_allow_spinning": False})
            self.assertEqual(worker._maai_spin_kwargs(_NewMaai, True), {"mimi_onnx_allow_spinning": True})
        fallback.assert_not_called()

    def test_old_maai_falls_back_to_patching_session_options(self) -> None:
        with mock.patch.object(worker, "_install_ort_spin_control") as fallback:
            self.assertEqual(worker._maai_spin_kwargs(_OldMaai, False), {})
        fallback.assert_called_once_with(False)

    def test_installed_maai_is_handled(self) -> None:
        # 入っている maai がどちらの版でも、Maai に渡せる引数か、差し替えのどちらかになる
        from maai import Maai  # type: ignore[import-not-found]

        with mock.patch.object(worker, "_install_ort_spin_control") as fallback:
            kw = worker._maai_spin_kwargs(Maai, False)
        self.assertTrue(kw == {"mimi_onnx_allow_spinning": False} or fallback.called)


if __name__ == "__main__":
    unittest.main()
