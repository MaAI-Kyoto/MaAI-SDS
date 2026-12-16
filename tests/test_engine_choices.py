"""ASR・TTS のエンジンの一覧（1 行＝モデル（実行系））。保存する値は変えずに、隠した欄と連動する。"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from maai_sds.gui.engine_choices import (  # noqa: E402
    ASR_ENGINE_CHOICES,
    HIDDEN_SUB_ATTRS,
    TTS_ENGINE_CHOICES,
    EngineChoiceCombo,
)

try:
    from PySide6.QtWidgets import QApplication, QComboBox
except ImportError:  # pragma: no cover
    QApplication = None

_REPO = Path(__file__).resolve().parents[1]
# 以前の一覧（保存値）。どれも新しい一覧から選べること。
_OLD_ASR = {"sherpa-onnx", "qwen3-asr-onnx", "nemotron-onnx", "sensevoice-onnx", "parakeet-onnx", "kanaria-onnx",
            "cohere-asr-onnx", "funasr-nano-onnx", "speechcpp-asr", "faster-whisper", "qwen3-asr",
            "nemotron-asr", "external-asr-tcp"}
_OLD_TTS = {"VOICEVOX", "VOICEVOX-Core", "Kokoro-RealtimeTTS", "Qwen3-TTS-CPP", "LFM2.5-Audio",
            "Cartesia-Realtime", "AivisSpeech", "Supertonic-3", "Irodori-v4", "Tsukasa", "TEMPLATE",
            "Phonon-40M"}


class ChoiceTableTest(unittest.TestCase):
    def test_every_saved_engine_value_is_still_selectable(self) -> None:
        self.assertEqual({c.engine for c in ASR_ENGINE_CHOICES}, _OLD_ASR)
        self.assertEqual({c.engine for c in TTS_ENGINE_CHOICES}, _OLD_TTS)

    def test_every_row_is_model_and_runtime_and_unique(self) -> None:
        for choices in (ASR_ENGINE_CHOICES, TTS_ENGINE_CHOICES):
            labels = [c.label for c in choices]
            self.assertEqual(len(labels), len(set(labels)))
            for label in labels:
                self.assertRegex(label, r"^.+（.+）$", label)

    def test_sub_values_exist_in_the_hidden_combos(self) -> None:
        from maai_sds import speechcpp

        speech_models = {name for name, _ in speechcpp.ASR_MODELS}
        for c in ASR_ENGINE_CHOICES:
            for attr, value in c.subs:
                self.assertEqual(attr, "asr_speechcpp_model_combo")
                self.assertIn(value, speech_models)
        # speech.cpp のモデルは全部一覧に出ている
        self.assertEqual({v for c in ASR_ENGINE_CHOICES for _a, v in c.subs}, speech_models)


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class ComboTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _controller(self):
        backend = QComboBox()
        for v in ("speechcpp", "audiocpp", "pytorch"):
            backend.addItem(v, v)
        model = QComboBox()
        for v in ("500m-v3", "v4.1-small-mf", "600m-v3-voicedesign"):
            model.addItem(v, v)
        ctrl = SimpleNamespace(irodori_backend_combo=backend, irodori_audiocpp_model_combo=model)
        ctrl.tts_engine_combo = EngineChoiceCombo(ctrl, TTS_ENGINE_CHOICES)
        backend.currentIndexChanged.connect(lambda _i: ctrl.tts_engine_combo.resync())
        model.currentIndexChanged.connect(lambda _i: ctrl.tts_engine_combo.resync())
        return ctrl

    def test_runtime_headers_cannot_be_selected(self) -> None:
        from PySide6.QtCore import Qt

        combo = self._controller().tts_engine_combo
        headers = [i for i in range(combo.count()) if combo.itemData(i) is None]
        self.assertEqual([combo.itemText(i) for i in headers],
                         list(dict.fromkeys(c.runtime for c in TTS_ENGINE_CHOICES)))
        for i in headers:
            self.assertEqual(combo.model().item(i).flags(), Qt.ItemFlag.NoItemFlags)
        self.assertEqual(combo.current_label(), "VOICEVOX（VOICEVOX Core）")  # 先頭の見出しではなく最初の行

    def test_every_row_sits_under_its_runtime(self) -> None:
        for choices in (ASR_ENGINE_CHOICES, TTS_ENGINE_CHOICES):
            seen: list[str] = []
            for c in choices:
                self.assertTrue(c.runtime, c.label)
                if not seen or seen[-1] != c.runtime:
                    self.assertNotIn(c.runtime, seen, f"{c.runtime} の行が離れている")
                    seen.append(c.runtime)

    def test_current_text_is_the_engine_value(self) -> None:
        ctrl = self._controller()
        self.assertEqual(ctrl.tts_engine_combo.currentText(), "VOICEVOX-Core")
        ctrl.tts_engine_combo.setCurrentText("Qwen3-TTS-CPP")
        self.assertEqual(ctrl.tts_engine_combo.currentText(), "Qwen3-TTS-CPP")
        self.assertEqual(ctrl.tts_engine_combo.current_label(), "Qwen3-TTS 1.7B CustomVoice（audio.cpp）")

    def test_picking_a_row_sets_the_hidden_runtime_and_model(self) -> None:
        ctrl = self._controller()
        combo = ctrl.tts_engine_combo
        row = combo.row_of("Irodori-TTS 600M v3 VoiceDesign（audio.cpp）")
        emitted: list[str] = []
        combo.engineChanged.connect(emitted.append)
        combo.setCurrentIndex(row)
        combo.activated.emit(row)  # ユーザーが選んだとき
        self.assertEqual(ctrl.irodori_backend_combo.currentData(), "audiocpp")
        self.assertEqual(ctrl.irodori_audiocpp_model_combo.currentData(), "600m-v3-voicedesign")
        self.assertEqual(combo.current_label(), "Irodori-TTS 600M v3 VoiceDesign（audio.cpp）")
        self.assertEqual(emitted, ["Irodori-v4"])
        # 同じエンジンの別の行へ移っても engineChanged は出ない（実行系だけ変わる）
        row2 = combo.row_of("Irodori-TTS（PyTorch）")
        combo.setCurrentIndex(row2)
        combo.activated.emit(row2)
        self.assertEqual(emitted, ["Irodori-v4"])
        self.assertEqual(ctrl.irodori_backend_combo.currentData(), "pytorch")

    def test_loading_an_old_config_selects_the_matching_row(self) -> None:
        ctrl = self._controller()
        combo = ctrl.tts_engine_combo
        # 設定の読み込み順：エンジン → 隠した欄
        combo.setCurrentText("Irodori-v4")
        ctrl.irodori_backend_combo.setCurrentIndex(ctrl.irodori_backend_combo.findData("audiocpp"))
        self.assertEqual(combo.current_label(), "Irodori-TTS 500M v3（audio.cpp）")
        ctrl.irodori_audiocpp_model_combo.setCurrentIndex(ctrl.irodori_audiocpp_model_combo.findData("v4.1-small-mf"))
        self.assertEqual(combo.current_label(), "Irodori-TTS v4.1 Small MF（audio.cpp）")
        ctrl.irodori_audiocpp_model_combo.setCurrentIndex(ctrl.irodori_audiocpp_model_combo.findData("600m-v3-voicedesign"))
        self.assertEqual(combo.current_label(), "Irodori-TTS 600M v3 VoiceDesign（audio.cpp）")


class IrodoriYomiRowsTest(unittest.TestCase):
    def test_yomi_rows_pick_backend_and_model(self) -> None:
        from maai_sds.gui.engine_choices import TTS_ENGINE_CHOICES

        rows = {c.label: dict(c.subs) for c in TTS_ENGINE_CHOICES if "Yomi" in c.label}
        self.assertEqual(rows["Irodori-TTS v4.1 Small MF Yomi・読み改善（speech.cpp）"],
                         {"irodori_backend_combo": "speechcpp", "irodori_speechcpp_model_combo": "yomi-mf"})
        self.assertEqual(rows["Irodori-TTS v4.1 Small MF Yomi・読み改善（audio.cpp）"],
                         {"irodori_backend_combo": "audiocpp", "irodori_audiocpp_model_combo": "v4.1-small-mf-yomi"})

    def test_v5_row_picks_speechcpp_and_the_v5_model(self) -> None:
        from maai_sds.gui.engine_choices import TTS_ENGINE_CHOICES

        rows = {c.label: dict(c.subs) for c in TTS_ENGINE_CHOICES}
        self.assertEqual(rows["Irodori-TTS v5 Small MF（speech.cpp）"],
                         {"irodori_backend_combo": "speechcpp",
                          "irodori_speechcpp_model_combo": "irodori-tts-v5-mf:q8_0"})


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class IrodoriBackendBoxesTest(unittest.TestCase):
    """Irodori の設定欄は、選んでいる動かし方（speech.cpp / audio.cpp / PyTorch）の枠だけを見せる。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_only_the_selected_backend_box_is_shown(self) -> None:
        import tempfile
        from unittest import mock

        import maai_sds.gui.controller as controller_module
        from maai_sds.gui.controller import MMDAgentController
        from maai_sds.ipc.process_service import DialogOrchestratorProcessService

        class _NoDevices:
            @staticmethod
            def query_devices(*_a, **_k):
                return []

        env = {k: v for k, v in os.environ.items() if k != "MAAI_SDS_CONTROLLER_CONFIG"}
        with tempfile.TemporaryDirectory() as tmp,                 mock.patch.dict(os.environ, env, clear=True),                 mock.patch.object(MMDAgentController, "APP_CONFIG_PATH", Path(tmp) / "controller_config.json"),                 mock.patch.object(DialogOrchestratorProcessService, "start", lambda *_a, **_k: None),                 mock.patch.object(controller_module, "sd", _NoDevices()):
            ctrl = MMDAgentController()
            try:
                boxes = ctrl.irodori_backend_boxes
                for backend in ("speechcpp", "audiocpp", "pytorch"):
                    ctrl.irodori_backend_combo.setCurrentIndex(ctrl.irodori_backend_combo.findData(backend))
                    self.assertEqual({k for k, b in boxes.items() if not b.isHidden()}, {backend})
                # 動かし方ごとの欄はそれぞれの枠に入っている（混ざっていない）
                self.assertIs(ctrl.irodori_audiocpp_steps_edit.parentWidget(), boxes["audiocpp"])
                self.assertIs(ctrl.irodori_speechcpp_device_combo.parentWidget(), boxes["speechcpp"])
                self.assertIs(ctrl.irodori_checkpoint_edit.parentWidget(), boxes["pytorch"])
            finally:
                ctrl.close()
                ctrl.deleteLater()
                self.app.processEvents()


class ManifestTest(unittest.TestCase):
    def test_web_gets_the_same_rows_and_hides_the_linked_fields(self) -> None:
        manifest = json.loads((_REPO / "src/maai_sds/web/ui_manifest.json").read_text(encoding="utf-8"))
        found: dict[str, dict] = {}
        hidden: set[str] = set()

        def walk(o):
            if isinstance(o, dict):
                if o.get("engine_choice"):
                    found[o["attr"]] = o
                if o.get("hidden") and o.get("attr"):
                    hidden.add(o["attr"])
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(manifest)
        self.assertEqual([i["label"] for i in found["asr_engine_combo"]["items"]],
                         [c.label for c in ASR_ENGINE_CHOICES])
        self.assertEqual([i["label"] for i in found["tts_engine_combo"]["items"]],
                         [c.label for c in TTS_ENGINE_CHOICES])
        values = [i["value"] for i in found["tts_engine_combo"]["items"]]
        self.assertEqual(len(values), len(set(values)))
        for item in found["asr_engine_combo"]["items"] + found["tts_engine_combo"]["items"]:
            for sub in item["subs"]:
                self.assertTrue(sub["config_key"], item["label"])
        self.assertEqual(hidden, set(HIDDEN_SUB_ATTRS))


if __name__ == "__main__":
    unittest.main()
