"""Linux で sherpa-onnx の libonnxruntime.so を置き換えるかどうか（ort_windows_preload）。

Docker のパッチ済み GPU 版は ORT 1.27.1 を同梱して VERS_1.27.1 を要求する。以前は版を見ずに
1.24.4 へのリンクで上書きし、``VERS_1.27.1 not found`` で ASR が起動しなかった。
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maai_sds.asr import ort_windows_preload as pre


def _write(path: Path, *versions: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = b"\x7fELF" + b"\0".join(f"VERS_{v}".encode() for v in versions) + b"\0tail"
    path.write_bytes(body)


class SherpaLinuxOrtTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base = self.root / "sherpa_onnx"
        self.origin = self.base / "lib"
        self.origin.mkdir(parents=True)
        self.cache = self.root / "cache" / "lib"
        _write(self.cache / "libonnxruntime.so.1.24.4", "1.24.4")
        self.download = mock.Mock(return_value=self.cache)
        patches = [
            mock.patch.object(pre, "_sherpa_package_dir", return_value=self.base),
            mock.patch.object(pre, "_download_linux_ort_1244", self.download),
            mock.patch.object(pre, "_linux_ort_cache_dir", return_value=self.root / "cache"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_bundled_version_that_satisfies_is_kept(self) -> None:
        _write(self.base / "_sherpa_onnx.cpython-312-x86_64-linux-gnu.so", "1.27.1")
        bundled = self.origin / "libonnxruntime.so.1.27.1"
        _write(bundled, "1.27.1")
        before = bundled.read_bytes()
        pre._ensure_linux_sherpa_ort()
        self.download.assert_not_called()
        self.assertFalse(bundled.is_symlink())
        self.assertEqual(bundled.read_bytes(), before)
        self.assertFalse((self.origin / "libonnxruntime.so.1.24.4").exists())

    def test_pypi_build_without_bundled_ort_gets_1244(self) -> None:
        _write(self.origin / "libsherpa-onnx-c-api.so", "1.24.4")
        pre._ensure_linux_sherpa_ort()
        self.download.assert_called_once()
        placed = self.origin / "libonnxruntime.so.1.24.4"
        self.assertTrue(placed.exists())
        self.assertEqual(pre._ort_version_symbols(placed.resolve()), {"1.24.4"})

    def test_pypi_build_already_set_up_is_left_alone(self) -> None:
        _write(self.origin / "libsherpa-onnx-c-api.so", "1.24.4")
        _write(self.origin / "libonnxruntime.so.1.24.4", "1.24.4")
        pre._ensure_linux_sherpa_ort()
        self.download.assert_not_called()

    def test_unknown_newer_requirement_is_not_overwritten_with_1244(self) -> None:
        _write(self.base / "_sherpa_onnx.so", "1.27.1")
        bundled = self.origin / "libonnxruntime.so"
        _write(bundled, "1.26.0")
        pre._ensure_linux_sherpa_ort()
        self.download.assert_not_called()
        self.assertEqual(pre._ort_version_symbols(bundled), {"1.26.0"})

    def test_unreadable_requirement_keeps_bundled_library(self) -> None:
        (self.base / "_sherpa_onnx.so").write_bytes(b"\x7fELF no version symbols")
        bundled = self.origin / "libonnxruntime.so"
        _write(bundled, "1.27.1")
        pre._ensure_linux_sherpa_ort()
        self.download.assert_not_called()
        self.assertEqual(pre._ort_version_symbols(bundled), {"1.27.1"})

    def test_providers_library_is_not_counted_as_the_runtime(self) -> None:
        _write(self.base / "_sherpa_onnx.so", "1.24.4")
        _write(self.origin / "libonnxruntime_providers_cuda.so", "1.24.4")
        pre._ensure_linux_sherpa_ort()
        self.download.assert_called_once()


if __name__ == "__main__":
    unittest.main()
