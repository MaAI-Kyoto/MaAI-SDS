"""Gradium の Phonon 40M ja（ptts）で動かす TTS エンジン。CPU だけで、最初の声まで 約 25 ms。

ptts（https://github.com/gradium-ai/xn-ptts、MIT または Apache-2.0）は PyTorch の要らない Rust 製の実行系で、
`tts-phonon` の extra で入る。**モデルは CC BY-NC 4.0（非商用）**で、Hugging Face で利用条件への同意が要る。
声はモデルに付いてくる 1 つだけで、選べない。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import engine_manager
from .. import paths as _paths
from ..audio.convert import StreamingPcm16Resampler, swap_pcm16_endian

MODEL_REPO = "gradium/phonon-40m-ja"
MODEL_REVISION = "3836dd92b398740fa098b4f1339adb057fa64a4a"
MODEL_FILES = ("config.json", "tokenizer.json", "default-voice.safetensors", "model.q8.gguf")
DEFAULT_MODEL_DIR = "phonon_models/phonon-40m-ja"
DEFAULT_THREADS = 8


def download_model(target: Path, log: Callable[[str], None] = print) -> Path:
    """モデル（約 75 MB）を取る。利用条件への同意とログインが要るので、できていなければ手順を案内する。"""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    target.mkdir(parents=True, exist_ok=True)
    try:
        for name in MODEL_FILES:
            if not (target / name).is_file():
                log(f"[get] {MODEL_REPO}/{name}")
                hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION, local_dir=str(target))
    except (GatedRepoError, RepositoryNotFoundError) as ex:
        raise RuntimeError(
            "Phonon のモデルを取得できません。次の 2 つを済ませてから、もう一度「適用」してください。\n"
            f"1. https://huggingface.co/{MODEL_REPO} を開き、利用条件に同意する（非商用の CC BY-NC 4.0）\n"
            "2. ターミナルで hf auth login を実行してログインする（Docker では環境変数 HF_TOKEN を渡す）"
        ) from ex
    return target


def main(argv: list[str]) -> int:
    """`setup_assets` の PhononModel から呼ぶ（python -m maai_sds.tts.engines_phonon <置き場所>）。"""
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    try:
        print(download_model(Path(argv[0]) if argv else _paths.data_root() / DEFAULT_MODEL_DIR))
    except RuntimeError as ex:
        print(f"[error] {ex}", file=sys.stderr)
        return 1
    return 0


class PhononEngine:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.model_dir = str(cfg.get("model_dir", "") or "").strip() or DEFAULT_MODEL_DIR
        self.threads = max(1, min(int(cfg.get("threads", 0) or DEFAULT_THREADS), 64))
        self._tts: Any = None

    def load(self) -> None:
        if self._tts is not None:
            return
        engine_manager.require_module_installed("ptts", "Phonon（ptts）")
        root = _paths.resolve_under_repo(self.model_dir)
        missing = [name for name in MODEL_FILES if not (root / name).is_file()]
        if missing:
            raise RuntimeError(
                f"Phonon のモデルがありません: {root}（{', '.join(missing)}）。"
                "GUI の「エンジン管理」で「Phonon 40M ja」にチェックを入れて「適用」してください。"
            )
        import ptts

        ptts.set_num_threads(self.threads)
        self._tts = ptts.TTS(str(root), device="cpu", lang="ja", quant="q8")
        print(f"[phonon] ready: {root} threads={self.threads} rate={self._tts.sample_rate}", file=sys.stderr, flush=True)

    def synthesize_stream(self, req: dict[str, Any], on_chunk: Callable[[bytes], None]) -> tuple[int, str]:
        if self._tts is None:
            raise RuntimeError("Phonon is not loaded")
        text = str(req.get("text", "")).strip()
        if not text:
            raise ValueError("'text' must not be empty")
        resampler = StreamingPcm16Resampler(int(self._tts.sample_rate), 16000)
        total = 0
        with self._tts.stream(text) as chunks:
            for chunk in chunks:
                pcm = np.round(np.clip(np.asarray(chunk, dtype=np.float32).reshape(-1), -1.0, 1.0) * 32767.0)
                out = resampler.process(pcm.astype("<i2").tobytes())
                if out:
                    total += len(out)
                    on_chunk(swap_pcm16_endian(out))
        return total, ""

    def synthesize(self, req: dict[str, Any]) -> tuple[bytes, str]:
        parts: list[bytes] = []
        self.synthesize_stream(req, parts.append)
        return b"".join(parts), ""

    def close(self) -> None:
        self._tts = None


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
