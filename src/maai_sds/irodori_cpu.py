"""irodori-cpu（Irodori-TTS v5 を CPU だけで動かす実行系）を `irodori-cpu worker` で動かす。

irodori-cpu は Apache-2.0 の C++ 実装（https://github.com/nyosegawa/irodori-cpu）で、speech.cpp と同じ
worker のプロトコルと同じモデルのファイル（GGUF）を使う。モデルの置き場所も speech.cpp と共用する
（`speechcpp_models/`）ので、v5 Small MF を speech.cpp で使っていれば取り直さない。

speech.cpp も CPU で動くが 1 文 約 4 秒かかる。irodori-cpu は 8 スレッドで 1 文 約 0.2 秒、最初の声まで
約 0.15 秒（Core Ultra 9 275HX の実測）。GPU を LLM に空けておきたいときや、GPU の無い PC 向け。
AVX2 の無い x86 の CPU でも動くが、とても遅い。

公式は Windows に対応しない方針なので、Windows 版は `scripts/irodori_cpu/` の直しを当てて自分たちで
ビルドしたものを GitHub Releases に置いている。Linux と macOS は公式のソースをそのままビルドする
（`setup_assets` の `IrodoriCpuRuntime`）。
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Callable

from . import paths as _paths
from . import speechcpp

VERSION = "0.1.8"
DEFAULT_MODEL = "irodori-tts-v5-mf:q8_0"
DEFAULT_THREADS = 8
VOICE_DIR_NAME = "irodori-cpu-voices"


def default_exe() -> str:
    return "vendor/irodori-cpu/irodori-cpu" + (".exe" if os.name == "nt" else "")


def require_exe(raw: str = "") -> Path:
    path = _paths.resolve_under_repo((raw or "").strip() or default_exe())
    if not path.is_file():
        raise RuntimeError(
            f"irodori-cpu の実行ファイルがありません: {path}。GUI の「エンジン管理」で"
            "「Irodori v5 Small MF（irodori-cpu）」にチェックを入れて「適用」してください。"
        )
    return path


def make_voice_file(exe: Path, wav: Path, model: str = DEFAULT_MODEL,
                    on_log: Callable[[str], None] | None = None) -> Path:
    """参照 WAV から声のファイルを作る（irodori-cpu は WAV を直接は受け取らない）。中身が同じ WAV なら使い回す。"""
    digest = hashlib.sha256(wav.read_bytes()).hexdigest()[:16]
    target = speechcpp.model_dir() / VOICE_DIR_NAME / f"{digest}-{VERSION}.voice.gguf"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    if on_log:
        on_log(f"irodori-cpu: 参照音声から声のファイルを作ります: {wav}")
    # 途中で止まったファイルを次回つかまないよう、別名で作ってから置き換える
    partial = target.with_name(f"{digest}-{os.getpid()}.voice.gguf")
    try:
        done = subprocess.run(
            [str(exe), "voice", "--model", model, str(wav), str(partial)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800,
            env=speechcpp._env(), creationflags=speechcpp._creationflags(),
        )
        if done.returncode != 0 or not partial.is_file():
            detail = (done.stderr or done.stdout or "").strip()[-600:]
            raise RuntimeError(f"irodori-cpu で参照音声を読み込めません（{wav}）: {detail}")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


class IrodoriCpuWorker(speechcpp.SpeechCppWorker):
    program = "irodori-cpu"

    def __init__(self, model: str = DEFAULT_MODEL, *, threads: int = DEFAULT_THREADS,
                 voices: dict[str, Path] | None = None, exe: str = "",
                 on_log: Callable[[str], None] | None = None) -> None:
        super().__init__(model, device="cpu", threads=threads, exe=exe, on_log=on_log)
        self.voices = dict(voices or {})

    def _find_exe(self, exe: str) -> Path:
        return require_exe(exe)

    def _command(self) -> list[str]:
        self.device = "cpu"
        args = [str(self.exe), "worker", self.model, "--precision", "int8"]
        if self.threads > 0:
            args += ["--threads", str(self.threads)]
        for name, path in self.voices.items():
            args += ["--add-voice", f"{name}={path}"]
        self.on_log(f"irodori-cpu {VERSION}: {self.model} を起動します（モデル: {speechcpp.model_dir()}）")
        return args
