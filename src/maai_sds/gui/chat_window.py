"""メイン画面の「会話」の欄を、別ウィンドウに出したり戻したりする。

会話の欄の中身（吹き出しの ChatView と、認識中・生成中の欄）をそのまま付け替えるだけなので、
会話を更新する処理（controller の voice_dialog_history_view など）は何も変えずに使える。

別ウィンドウにしている間は、メイン画面の左の列を隠して右の操作の列だけにする（会話を別のモニターに
大きく出し、操作の窓は小さくしておける）。別ウィンドウを閉じるか「メイン画面に戻す」で元に戻る。
別ウィンドウにしていたかどうかは QSettings（window_state と同じ保存先）に覚えて、次の起動でも同じにする。
位置・大きさは window_state が "chat" として覚える。

別ウィンドウでは文字の大きさを変えられる（「A−」「A＋」、Ctrl + ＋ / − / 0）。デモ動画にアバター・プロットと
並べて録るとき、既定の大きさでは小さくて読めないため。大きさも QSettings に覚える。メイン画面に戻すと既定の大きさに戻る。
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

_DETACHED_KEY = "chat/detached"
_ZOOM_KEY = "chat/zoom"
ZOOM_MIN, ZOOM_MAX, ZOOM_STEP = 0.8, 3.0, 0.15
# 文字の大きさの元（gui/theme.py の会話の欄の値）。倍率を掛けて、別ウィンドウの中だけに当てる。
_BASE_PT = {"bubble-text": 10.5, "bubble-name": 8.5, "live-text": 10.0, "caption": 9.0}


def zoom_style_sheet(zoom: float) -> str:
    """会話の欄の文字を zoom 倍にするスタイル（中身の QWidget に当てる。アプリ全体のスタイルより優先される）。"""
    if abs(zoom - 1.0) < 1e-6:
        return ""
    return " ".join(
        f'QLabel[role="{role}"] {{ font-size: {pt * zoom:.1f}pt; }}' for role, pt in _BASE_PT.items()
    )


def _default_settings() -> QSettings:
    from .window_state import APPLICATION, ORGANIZATION

    return QSettings(ORGANIZATION, APPLICATION)


class _ChatWindow(QWidget):
    def __init__(self, parent: QWidget, on_close: Callable[[], None]) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self._on_close = on_close
        self.shutting_down = False

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt の名前
        # 利用者が閉じたら会話をメイン画面へ戻す（アプリの終了時は戻さず、別ウィンドウだったことを覚えたまま閉じる）
        if not self.shutting_down:
            self._on_close()
        super().closeEvent(event)


class ChatPopout:
    def __init__(
        self,
        controller: QWidget,
        content: QWidget,
        box_layout: QVBoxLayout,
        left_host: QWidget,
        toggle_button: QPushButton | None = None,
        settings_factory: Callable[[], QSettings] = _default_settings,
        hide_when_detached: list[QWidget] | None = None,
    ) -> None:
        self._controller = controller
        self._content = content
        self._box_layout = box_layout
        self._left_host = left_host
        self._toggle_button = toggle_button
        self._settings_factory = settings_factory
        # 別ウィンドウにしている間に隠すもの（上の帯の状態の印。同じ情報は右の列にもある）。
        # 隠さないと上の帯の幅で窓が右の列の幅まで縮まない。
        self._hide_when_detached = list(hide_when_detached or [])
        self._main_width: int | None = None
        self._detached = False

        self.window = _ChatWindow(controller, on_close=self.attach)
        self.window.setWindowTitle("会話 - MaAI-SDS")
        self.window.resize(560, 760)
        layout = QVBoxLayout(self.window)
        layout.setContentsMargins(10, 10, 10, 10)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addStretch(1)
        back = QPushButton("メイン画面に戻す")
        back.setStyleSheet("QPushButton { padding: 1px 8px; font-size: 11px; }")
        back.setFixedHeight(22)
        back.setToolTip("会話の欄をメイン画面の左に戻します（このウィンドウを閉じても戻ります）。")
        back.clicked.connect(self.attach)
        self._zoom = self._load_zoom()
        for text, step, tip in (("A−", -ZOOM_STEP, "文字を小さく（Ctrl + −）"), ("A＋", ZOOM_STEP, "文字を大きく（Ctrl + ＋）")):
            btn = QPushButton(text)
            btn.setStyleSheet("QPushButton { padding: 1px 8px; font-size: 11px; }")
            btn.setFixedHeight(22)
            btn.setToolTip(tip + "。Ctrl + 0 で元の大きさ")
            btn.clicked.connect(lambda _checked=False, s=step: self.set_zoom(self._zoom + s))
            bar.addWidget(btn)
        for keys, delta in (("Ctrl++", ZOOM_STEP), ("Ctrl+=", ZOOM_STEP), ("Ctrl+-", -ZOOM_STEP)):
            QShortcut(QKeySequence(keys), self.window, activated=lambda d=delta: self.set_zoom(self._zoom + d))
        QShortcut(QKeySequence("Ctrl+0"), self.window, activated=lambda: self.set_zoom(1.0))
        bar.addWidget(back)
        layout.addLayout(bar)
        self._window_layout = layout
        if toggle_button is not None:
            toggle_button.clicked.connect(self.toggle)
        self._update_button()

    def is_detached(self) -> bool:
        return self._detached

    def toggle(self) -> None:
        if self._detached:
            self.attach()
        else:
            self.detach()

    def detach(self) -> None:
        if self._detached:
            self.window.raise_()
            self.window.activateWindow()
            return
        self._detached = True
        self._main_width = self._controller.width()
        self._window_layout.addWidget(self._content, 1)
        self._apply_zoom()
        self._left_host.setVisible(False)
        for w in self._hide_when_detached:
            w.setVisible(False)
        self.window.show()
        self.window.raise_()
        self._save(True)
        self._update_button()
        # 右の列だけになった分、メイン画面の幅を詰める（レイアウトが落ち着いてから）
        QTimer.singleShot(0, self._shrink_main)

    def attach(self) -> None:
        if not self._detached:
            return
        self._detached = False
        self._box_layout.addWidget(self._content, 1)
        self._content.setStyleSheet("")  # メイン画面では既定の大きさ
        self._refit_bubbles()
        self._left_host.setVisible(True)
        for w in self._hide_when_detached:
            w.setVisible(True)
        if self.window.isVisible():
            self.window.hide()
        self._save(False)
        self._update_button()
        if self._main_width:
            width = self._main_width
            QTimer.singleShot(0, lambda: self._controller.resize(width, self._controller.height()))

    def restore(self) -> None:
        """前回の終了時に別ウィンドウだったら、別ウィンドウで開く（起動後に 1 回呼ぶ）。"""
        if self._load():
            self.detach()

    @property
    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, zoom: float) -> None:
        """別ウィンドウの文字の大きさ（倍率）。"""
        self._zoom = round(max(ZOOM_MIN, min(ZOOM_MAX, float(zoom))), 2)
        if self._detached:
            self._apply_zoom()
        try:
            s = self._settings_factory()
            s.setValue(_ZOOM_KEY, self._zoom)
            s.sync()
        except Exception:  # noqa: BLE001 - 覚えられなくても動作は続ける
            pass

    def _apply_zoom(self) -> None:
        self._content.setStyleSheet(zoom_style_sheet(self._zoom))
        self._refit_bubbles()

    def _refit_bubbles(self) -> None:
        # 吹き出しの幅は文字の大きさから決めているので、大きさを変えたら合わせ直す
        for view in self._content.findChildren(QWidget):
            refit = getattr(view, "_apply_bubble_width", None)
            if callable(refit):
                QTimer.singleShot(0, refit)

    def _load_zoom(self) -> float:
        try:
            v: Any = self._settings_factory().value(_ZOOM_KEY, 1.0)
            return round(max(ZOOM_MIN, min(ZOOM_MAX, float(v))), 2)
        except Exception:  # noqa: BLE001
            return 1.0

    def shutdown(self) -> None:
        """アプリの終了時。別ウィンドウだったことは覚えたまま閉じる。"""
        self.window.shutting_down = True
        self.window.close()

    def _shrink_main(self) -> None:
        """メイン画面を、もともとの右の列だけの幅にする。"""
        layout = self._controller.layout()
        if layout is not None:
            layout.activate()
        hint = self._controller.minimumSizeHint().width()
        if hint > 0:
            self._controller.resize(hint, self._controller.height())

    def _update_button(self) -> None:
        if self._toggle_button is None:
            return
        # ボタンは会話の欄の右上にあり、別ウィンドウにしている間は欄ごと隠れる。戻すのは会話の窓の側で行う。
        self._toggle_button.setText("別ウィンドウ")
        self._toggle_button.setToolTip(
            "会話の欄を別ウィンドウに出します（別のモニターに大きく出すときなど）。"
            "メイン画面は右の操作の列だけになります。戻すときは会話の窓の「メイン画面に戻す」か、窓を閉じます。")

    def _save(self, detached: bool) -> None:
        try:
            s = self._settings_factory()
            s.setValue(_DETACHED_KEY, bool(detached))
            s.sync()
        except Exception:  # noqa: BLE001 - 覚えられなくても動作は続ける
            pass

    def _load(self) -> bool:
        try:
            v: Any = self._settings_factory().value(_DETACHED_KEY, False)
        except Exception:  # noqa: BLE001
            return False
        return v is True or str(v).lower() in ("true", "1")
