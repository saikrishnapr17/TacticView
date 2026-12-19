"""Menu bar app: hotkey -> freeze the screen -> draw a zone -> tactical explanation.

With Live mode on, the last few seconds of the screen are kept in memory and the
explanation comes from a video model watching how the moment developed.

Controls on the overlay
    drag            draw a freehand zone (hold Shift for a rectangle)
    click           analyse the whole frame
    hover           details for one player
    right-click     cycle a player's team (A -> B -> other)
    B then click    mark where the ball is
    N               draw a new zone on the same frame
    R               re-run the explanation
    Esc             close
"""
from __future__ import annotations

import html
import sys
import threading

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QAction, QColor, QCursor, QFont, QGuiApplication, QIcon, QImage, QPainter,
                           QPainterPath, QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QLabel, QLineEdit, QMenu, QScrollArea,
                               QSystemTrayIcon, QToolTip, QVBoxLayout, QWidget)

from . import explain as explain_mod
from . import video_explain
from .pipeline import Capture, detector
from .recorder import ScreenRecorder
from .scene import player_tooltip

HOTKEY_LABEL = "⌥⇧T"
_VK_T = 17  # macOS virtual key code for T

TEAM_FALLBACK = {"A": QColor("#e5484d"), "B": QColor("#3e8ef7"), "O": QColor("#f5d90a")}


# --------------------------------------------------------------------------- helpers

def qimage_to_bgr(img: QImage) -> np.ndarray:
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    arr = np.frombuffer(img.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)[:, : w * 3]
    return cv2.cvtColor(arr.reshape(h, w, 3), cv2.COLOR_RGB2BGR).copy()


def grab_screen(screen) -> QPixmap | None:
    pix = screen.grabWindow(0)
    if not pix.isNull():
        return pix
    try:  # fallback for platforms where Qt can't grab
        import mss

        g = screen.geometry()
        with mss.mss() as sct:
            shot = sct.grab({"left": g.x(), "top": g.y(), "width": g.width(), "height": g.height()})
        img = QImage(bytes(shot.bgra), shot.width, shot.height, QImage.Format.Format_ARGB32).copy()
        pix = QPixmap.fromImage(img)
        pix.setDevicePixelRatio(shot.width / g.width())
        return pix
    except Exception:
        return None


def _mac_float_above_everything(widget: QWidget) -> None:
    """Let the overlay appear over full-screen apps (e.g. a full-screen YouTube tab) on macOS."""
    if sys.platform != "darwin":
        return
    try:
        import objc
        from AppKit import (NSApp, NSWindowCollectionBehaviorCanJoinAllSpaces,
                            NSWindowCollectionBehaviorFullScreenAuxiliary)

        view = objc.objc_object(c_void_p=int(widget.winId()))
        win = view.window()
        win.setCollectionBehavior_(NSWindowCollectionBehaviorCanJoinAllSpaces
                                   | NSWindowCollectionBehaviorFullScreenAuxiliary)
        win.setLevel_(101)  # NSPopUpMenuWindowLevel
        NSApp.activateIgnoringOtherApps_(True)
    except Exception:
        pass


def _mac_menu_bar_only() -> None:
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication, NSApplicationActivationPolicyAccessory

        NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    except Exception:
        pass


def tray_icon() -> QIcon:
    pix = QPixmap(44, 44)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor("black"), 3.5)
    p.setPen(pen)
    p.drawRoundedRect(QRectF(4, 9, 36, 26), 3, 3)
    p.drawLine(22, 9, 22, 35)
    p.drawEllipse(QPointF(22, 22), 5, 5)
    p.end()
    icon = QIcon(pix)
    icon.setIsMask(True)
    return icon


# --------------------------------------------------------------------------- hotkey

class Bridge(QObject):
    """Carries events from background threads onto the Qt main thread."""
    fired = Signal()
    status = Signal(str)


class Hotkey:
    """Global ⌥⇧T via pynput. Needs Accessibility / Input Monitoring permission on macOS."""

    def __init__(self, bridge: Bridge):
        self.bridge = bridge
        self.listener = None
        self.trusted = None
        self._mods: set[str] = set()

    def start(self) -> None:
        try:
            from pynput import keyboard
        except Exception:
            self.trusted = False
            return
        K = keyboard.Key
        alt = {K.alt, getattr(K, "alt_l", K.alt), getattr(K, "alt_r", K.alt)}
        shift = {K.shift, getattr(K, "shift_l", K.shift), getattr(K, "shift_r", K.shift)}

        def on_press(key):
            if key in alt:
                self._mods.add("alt")
            elif key in shift:
                self._mods.add("shift")
            elif getattr(key, "vk", None) == _VK_T and self._mods >= {"alt", "shift"}:
                self.bridge.fired.emit()

        def on_release(key):
            if key in alt:
                self._mods.discard("alt")
            elif key in shift:
                self._mods.discard("shift")

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.daemon = True
        self.listener.start()
        self.listener.wait()
        self.trusted = bool(getattr(self.listener, "IS_TRUSTED", True))


# --------------------------------------------------------------------------- worker

class Jobs(QObject):
    progress = Signal(int, str)
    scene = Signal(int, dict)
    explained = Signal(int, dict)
    failed = Signal(int, str)


# --------------------------------------------------------------------------- panel

class Panel(QFrame):
    asked = Signal(str)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setStyleSheet("""
            #panel { background: rgba(18,20,24,238); border: 1px solid rgba(255,255,255,40); border-radius: 12px; }
            QLabel { color: #e8eaed; font-size: 13px; }
            QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }
            QLineEdit { background: rgba(255,255,255,18); color: #e8eaed; border: 1px solid rgba(255,255,255,40);
                        border-radius: 8px; padding: 6px 8px; font-size: 13px; }
        """)
        self.setFixedWidth(400)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.label)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(scroll, 1)
        self.input = QLineEdit()
        self.input.setPlaceholderText("Ask about this zone…  (Enter)")
        self.input.returnPressed.connect(lambda: self.asked.emit(self.input.text()))
        lay.addWidget(self.input)

    def show_html(self, body: str) -> None:
        self.label.setText(body)


def render_explanation(exp: dict, status: str = "") -> str:
    e = {k: html.escape(str(v)) if isinstance(v, str) else v for k, v in exp.items()}
    parts = [f"<div style='font-size:16px; font-weight:600; color:#fff'>{e['headline']}</div>",
             f"<p>{e['whats_happening']}</p>"]
    for kp in exp.get("key_points", []):
        parts.append(f"<p><b>{html.escape(kp.get('title', ''))}.</b> {html.escape(kp.get('detail', ''))}</p>")
    parts.append(f"<p><b>Next:</b> {e['what_next']}</p>")
    model = exp.get("model", "?")
    tail = "" if "video" in model else " Distances are rough estimates."
    parts.append(f"<p style='color:#9aa0a6; font-size:11px'>{e['confidence_note']}<br>"
                 f"Model: {html.escape(model)}.{tail}</p>")
    if status:
        parts.insert(0, f"<p style='color:#f5d90a; font-size:12px'>{html.escape(status)}</p>")
    return "".join(parts)


# --------------------------------------------------------------------------- overlay

class Overlay(QWidget):
    closed = Signal()

    def __init__(self, screen, pixmap: QPixmap, frame_bgr: np.ndarray, fit: bool = False, clip_source=None):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setGeometry(screen.geometry())

        self.pixmap = pixmap
        self.capture = Capture(frame_bgr, clip_source)
        self.fh, self.fw = frame_bgr.shape[:2]
        self.img_rect = self._fit_rect(fit)

        self.state = "draw"          # draw | busy | result
        self.ball_mode = False
        self.drawing = False
        self.rect_mode = False
        self.zone_w: list[QPointF] = []   # widget coords
        self.scene: dict | None = None
        self.explanation: dict | None = None
        self.status = ""
        self.question: str | None = None
        self.job = 0

        self.jobs = Jobs()
        self.jobs.progress.connect(self._on_progress)
        self.jobs.scene.connect(self._on_scene)
        self.jobs.explained.connect(self._on_explained)
        self.jobs.failed.connect(self._on_failed)

        self.panel = Panel(self)
        self.panel.hide()
        self.panel.asked.connect(self._on_ask)

        # Start detection straight away while the user is still drawing.
        threading.Thread(target=self._prefetch, daemon=True).start()

    # ---- geometry

    def _fit_rect(self, fit: bool) -> QRectF:
        W, H = self.width(), self.height()
        if not fit:
            return QRectF(0, 0, W, H)
        s = min(W / self.fw, H / self.fh)
        w, h = self.fw * s, self.fh * s
        return QRectF((W - w) / 2, (H - h) / 2, w, h)

    def w2f(self, p: QPointF) -> tuple[float, float]:
        r = self.img_rect
        return ((p.x() - r.x()) * self.fw / r.width(), (p.y() - r.y()) * self.fh / r.height())

    def f2w(self, x: float, y: float) -> QPointF:
        r = self.img_rect
        return QPointF(r.x() + x * r.width() / self.fw, r.y() + y * r.height() / self.fh)

    def zone_frame(self) -> np.ndarray | None:
        if len(self.zone_w) < 3:
            return None
        return np.array([self.w2f(p) for p in self.zone_w], float)

    # ---- lifecycle

    def present(self) -> None:
        self.show()
        _mac_float_above_everything(self)
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def closeEvent(self, ev):
        self.job += 1  # drop late results
        self.closed.emit()
        super().closeEvent(ev)

    # ---- background work

    def _prefetch(self):
        try:
            self.capture.detect()
            self.capture.clip()  # decode the Live mode footage while the user draws
        except Exception:
            pass  # _run calls these again and reports the error

    def _run(self, explain_only: bool = False):
        self.job += 1
        job, zone, question = self.job, self.zone_frame(), self.question
        self.state = "busy" if not explain_only else self.state
        self.update()

        def work():
            try:
                if not explain_only:
                    self.jobs.progress.emit(job, "Finding players and the ball…")
                    self.capture.detect()
                    scene = self.capture.analyze(zone)
                    self.jobs.scene.emit(job, scene)
                else:
                    scene = self.capture.analyze(zone)
                exp = self.capture.explain_moment(zone, scene, question,
                                                  progress=lambda text: self.jobs.progress.emit(job, text))
                self.jobs.explained.emit(job, exp)
            except Exception as e:
                self.jobs.failed.emit(job, f"{type(e).__name__}: {e}")

        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, job, text):
        if job == self.job:
            self.status = text
            if self.panel.isVisible() and self.explanation:
                self.panel.show_html(render_explanation(self.explanation, text))
            self.update()

    def _on_scene(self, job, scene):
        if job != self.job:
            return
        self.scene = scene
        self.state = "result"
        quick = explain_mod.rule_based(scene)
        quick["model"] = "quick read (local model still thinking)"
        self.explanation = quick
        self._place_panel()
        self.panel.show_html(render_explanation(quick, self.status))
        self.panel.show()
        self.update()

    def _on_explained(self, job, exp):
        if job != self.job:
            return
        self.explanation = exp
        self.status = ""
        self.panel.show_html(render_explanation(exp))
        self.update()

    def _on_failed(self, job, msg):
        if job != self.job:
            return
        self.status = ""
        self.state = "result" if self.scene else "draw"
        self._place_panel()
        self.panel.show_html(f"<p style='color:#ff8a80'><b>Something went wrong.</b></p><p>{html.escape(msg)}</p>")
        self.panel.show()
        self.update()

    def _on_ask(self, text: str):
        self.question = text or None
        self._run(explain_only=True)

    def _rescore(self, reason: str):
        """Teams or ball changed: recompute facts instantly, then refresh the explanation."""
        self.scene = self.capture.analyze(self.zone_frame())
        quick = explain_mod.rule_based(self.scene)
        quick["model"] = "quick read"
        self.explanation = quick
        self.panel.show_html(render_explanation(quick, reason))
        self.update()

    def _place_panel(self):
        W, H = self.width(), self.height()
        ph = min(int(H * 0.62), 560)
        self.panel.setFixedHeight(ph)
        zr = QPolygonF(self.zone_w).boundingRect() if len(self.zone_w) >= 3 else self.img_rect
        pw = self.panel.width()
        if zr.right() + 16 + pw <= W - 12:
            x = zr.right() + 16
        elif zr.left() - 16 - pw >= 12:
            x = zr.left() - 16 - pw
        else:
            x = W - pw - 16
        y = min(max(zr.top(), 56), H - ph - 16)
        self.panel.move(int(x), int(y))

    # ---- input

    def keyPressEvent(self, ev):
        k = ev.key()
        if k == Qt.Key.Key_Escape:
            if self.ball_mode:
                self.ball_mode = False
                self.update()
            else:
                self.close()
        elif k == Qt.Key.Key_N:
            self.state, self.zone_w, self.scene, self.explanation, self.question = "draw", [], None, None, None
            self.panel.hide()
            self.job += 1
            self.update()
        elif k == Qt.Key.Key_R and self.scene is not None:
            self._run(explain_only=True)
        elif k == Qt.Key.Key_B and self.state == "result":
            self.ball_mode = True
            self.update()

    def mousePressEvent(self, ev):
        pos = ev.position()
        if self.state == "draw" and ev.button() == Qt.MouseButton.LeftButton:
            self.drawing = True
            self.rect_mode = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.zone_w = [pos]
        elif self.state == "result" and self.ball_mode and ev.button() == Qt.MouseButton.LeftButton:
            self.ball_mode = False
            self.capture.ball_override = self.w2f(pos)
            self._rescore("Ball moved. Re-explaining…")
            self._run(explain_only=True)
        elif self.state == "result" and ev.button() == Qt.MouseButton.RightButton:
            p = self._player_at(pos)
            if p is not None:
                nxt = {"A": "B", "B": "O", "O": "A"}[p.team]
                self.capture.set_team(p.id, nxt)
                self._rescore("Teams changed. Press R to refresh the explanation.")

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        if self.drawing:
            if self.rect_mode:
                a = self.zone_w[0]
                self.zone_w = [a, QPointF(pos.x(), a.y()), pos, QPointF(a.x(), pos.y())]
            elif (pos - self.zone_w[-1]).manhattanLength() > 3:
                self.zone_w.append(pos)
            self.update()
        elif self.state == "result" and self.scene is not None:
            p = self._player_at(pos)
            if p is not None:
                QToolTip.showText(ev.globalPosition().toPoint(), player_tooltip(self.scene, p.id), self)
            else:
                QToolTip.hideText()

    def mouseReleaseEvent(self, ev):
        if not self.drawing:
            return
        self.drawing = False
        if len(self.zone_w) < 3 or QPolygonF(self.zone_w).boundingRect().width() < 12:
            self.zone_w = []  # a click means "the whole frame"
        self._run()

    def _player_at(self, pos: QPointF):
        det = self.capture.det
        if det is None:
            return None
        hits = []
        for p in det.players:
            x1, y1, x2, y2 = p.box
            r = QRectF(self.f2w(x1, y1), self.f2w(x2, y2)).adjusted(-3, -3, 3, 3)
            if r.contains(pos):
                hits.append((r.width() * r.height(), p))
        return min(hits, key=lambda t: t[0])[1] if hits else None

    # ---- painting

    def _team_color(self, team: str) -> QColor:
        det = self.capture.det
        if det and team in det.team_colors:
            b, g, r = det.team_colors[team]
            c = QColor(r, g, b)
            if c.lightnessF() < 0.25:
                c = c.lighter(220)
            return c
        return TEAM_FALLBACK[team]

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        p.drawPixmap(self.img_rect, self.pixmap, QRectF(self.pixmap.rect()))

        # Dim everything outside the zone.
        shade = QPainterPath()
        shade.addRect(QRectF(self.rect()))
        if len(self.zone_w) >= 3:
            zp = QPainterPath()
            zp.addPolygon(QPolygonF(self.zone_w))
            zp.closeSubpath()
            shade = shade.subtracted(zp)
        p.fillPath(shade, QColor(0, 0, 0, 110 if self.state == "draw" and not self.zone_w else 90))
        if len(self.zone_w) >= 2:
            p.setPen(QPen(QColor(255, 255, 255, 235), 2.2, Qt.PenStyle.DashLine))
            poly = QPolygonF(self.zone_w)
            p.drawPolyline(poly) if self.drawing and not self.rect_mode else p.drawPolygon(poly)

        if self.state == "result" and self.scene is not None:
            self._paint_scene(p)

        self._paint_hint(p)
        p.end()

    def _paint_scene(self, p: QPainter):
        det, scene = self.capture.det, self.scene
        carrier = scene["carrier"]
        by_id = {pl.id: pl for pl in det.players}

        if carrier and carrier["id"] in by_id:
            c = by_id[carrier["id"]]
            a = self.f2w(*c.foot)
            for opt in carrier["options"]:
                if opt["id"] not in by_id:
                    continue
                b = self.f2w(*by_id[opt["id"]].foot)
                ok = opt["lane"] == "open"
                p.setPen(QPen(QColor(80, 220, 120, 220) if ok else QColor(255, 90, 90, 200), 2.2,
                              Qt.PenStyle.SolidLine if ok else Qt.PenStyle.DashLine))
                p.drawLine(a, b)

        font = QFont()
        font.setPointSizeF(10.5)
        font.setBold(True)
        p.setFont(font)
        for pl in det.players:
            col = self._team_color(pl.team)
            foot = self.f2w(*pl.foot)
            rx = min(22.0, max(7.0, (self.f2w(pl.box[2], 0).x() - self.f2w(pl.box[0], 0).x()) * 0.45))
            p.setPen(QPen(QColor(0, 0, 0, 200), 4))
            p.drawEllipse(foot, rx, rx * 0.38)
            p.setPen(QPen(col, 2.4))
            p.drawEllipse(foot, rx, rx * 0.38)
            if carrier and pl.id == carrier["id"]:
                p.setPen(QPen(QColor("#f5d90a"), 2.5))
                p.drawEllipse(foot, rx * 1.5, rx * 0.6)
            top = self.f2w(pl.box[0], pl.box[1])
            label_pos = QPointF((top.x() + self.f2w(pl.box[2], 0).x()) / 2 - 10, top.y() - 5)
            p.setPen(QPen(QColor(0, 0, 0), 1))
            p.drawText(label_pos + QPointF(1, 1), pl.id)
            p.setPen(col)
            p.drawText(label_pos, pl.id)

        ball = self.capture.ball_override or det.ball
        if ball is not None:
            b = self.f2w(*ball)
            p.setPen(QPen(QColor(0, 0, 0), 4))
            p.drawEllipse(b + QPointF(0, -7), 7, 7)
            p.setPen(QPen(QColor("#f5d90a"), 2))
            p.drawEllipse(b + QPointF(0, -7), 7, 7)

    def _paint_hint(self, p: QPainter):
        if self.ball_mode:
            text = "Click where the ball is  ·  Esc cancel"
        elif self.state == "draw" and self.capture.live:
            text = "LIVE · Draw around a zone  ·  Shift = rectangle  ·  Click = whole frame  ·  Esc close"
        elif self.state == "draw":
            text = "Draw around a zone  ·  Shift = rectangle  ·  Click = whole frame  ·  Esc close"
        elif self.state == "busy":
            text = self.status or "Working…"
        else:
            text = (("" if not self.status else self.status + "  ·  ")
                    + "Hover a player  ·  Right-click = change team  ·  B = mark ball  ·  N = new zone  ·  R = refresh  ·  Esc")
        font = QFont()
        font.setPointSizeF(12.5)
        p.setFont(font)
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(text) + 32
        r = QRectF((self.width() - w) / 2, 14, w, 34)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(18, 20, 24, 230))
        p.drawRoundedRect(r, 10, 10)
        p.setPen(QColor("#e8eaed"))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)


# --------------------------------------------------------------------------- app

class TacticViewApp(QObject):
    def __init__(self, app: QApplication):
        super().__init__()
        self.app = app
        self.overlay: Overlay | None = None

        self.bridge = Bridge()
        self.bridge.fired.connect(self.capture_screen)
        self.bridge.status.connect(lambda text: self.status_act.setText(text))
        self.hotkey = Hotkey(self.bridge)
        self.hotkey.start()

        self.tray = QSystemTrayIcon(tray_icon())
        self.tray.setToolTip("TacticView")
        menu = QMenu()
        act = QAction(f"Capture zone  ({HOTKEY_LABEL})", menu)
        act.triggered.connect(lambda: QTimer.singleShot(250, self.capture_screen))  # let the menu close first
        menu.addAction(act)
        self.recorder = ScreenRecorder()
        self.live_act = QAction("Live mode (explain the last few seconds)", menu)
        self.live_act.setCheckable(True)
        self.live_act.toggled.connect(self.set_live)
        menu.addAction(self.live_act)
        self.region_timer = QTimer(self)
        self.region_timer.setInterval(1000)
        self.region_timer.timeout.connect(self._follow_cursor_screen)
        open_act = QAction("Analyse an image file…", menu)
        open_act.triggered.connect(self.open_image)
        menu.addAction(open_act)
        menu.addSeparator()
        self.status_act = QAction("Checking local models…", menu)
        self.status_act.setEnabled(False)
        menu.addAction(self.status_act)
        if not self.hotkey.trusted:
            warn = QAction(f"{HOTKEY_LABEL} needs Accessibility permission (see README)", menu)
            warn.setEnabled(False)
            menu.addAction(warn)
        menu.addSeparator()
        quit_act = QAction("Quit TacticView", menu)
        quit_act.triggered.connect(app.quit)
        menu.addAction(quit_act)
        self.menu = menu
        self.tray.setContextMenu(menu)
        self.tray.show()

        threading.Thread(target=self._warm_up, daemon=True).start()

    def _warm_up(self):
        """Load YOLO and the vision model in the background so the first capture is quick."""
        models = explain_mod.installed_models()
        if not models:
            text = "Ollama not running: explanations will be rule-based"
        elif explain_mod._has(models, explain_mod.VISION_MODEL):
            text = f"Model: {explain_mod.VISION_MODEL}"
        elif explain_mod._has(models, explain_mod.TEXT_MODEL):
            text = f"Model: {explain_mod.TEXT_MODEL} (text only)"
        else:
            text = "No TacticView model installed in Ollama"
        self.bridge.status.emit(text)
        try:
            detector().load()
        except Exception:
            pass
        if models:
            try:
                import httpx

                model = (explain_mod.VISION_MODEL if explain_mod._has(models, explain_mod.VISION_MODEL)
                         else explain_mod.TEXT_MODEL)
                httpx.post(f"{explain_mod.OLLAMA_URL}/api/chat",
                           json={"model": model, "messages": [], "keep_alive": "15m"}, timeout=120)
            except Exception:
                pass

    # ---- live mode

    @staticmethod
    def _region(screen) -> tuple[int, int, int, int]:
        g = screen.geometry()
        return (g.x(), g.y(), g.width(), g.height())

    def _follow_cursor_screen(self):
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        self.recorder.region = self._region(screen)

    def set_live(self, on: bool):
        if on:
            self._follow_cursor_screen()
            self.recorder.start()
            self.region_timer.start()
            if video_explain.available():
                video_explain.preload()
                self.tray.setToolTip("TacticView · Live")
            else:
                self.tray.showMessage("TacticView", f"Live mode is recording, but {video_explain.MODEL_ID} "
                                      "isn't downloaded, so explanations will use the paused frame only.")
        else:
            self.region_timer.stop()
            self.recorder.stop()
            self.tray.setToolTip("TacticView")

    # ---- capture

    def capture_screen(self):
        if self.overlay is not None:
            self.overlay.close()
            QTimer.singleShot(200, self.capture_screen)  # wait for it to disappear before grabbing
            return
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        clip_source = None
        if self.recorder.running:
            self.recorder.pause(True)  # keep the overlay itself out of the recording
            region = self._region(screen)
            clip_source = lambda: self.recorder.clip(region)  # noqa: E731
        pix = grab_screen(screen)
        if pix is None or pix.isNull():
            self.recorder.pause(False)
            self.tray.showMessage("TacticView", "Couldn't capture the screen. Check Screen Recording permission.")
            return
        self._show(screen, pix, qimage_to_bgr(pix.toImage()), fit=False, clip_source=clip_source)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(None, "Open a match frame", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        frame = cv2.imread(path)
        if frame is None:
            self.tray.showMessage("TacticView", f"Couldn't open {path}")
            return
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        self._show(screen, QPixmap(path), frame, fit=True)

    def _show(self, screen, pix, frame, fit, clip_source=None):
        self.overlay = Overlay(screen, pix, frame, fit=fit, clip_source=clip_source)
        self.overlay.closed.connect(self._on_closed)
        self.overlay.present()

    def _on_closed(self):
        self.overlay = None
        self.recorder.pause(False)


def run() -> int:
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("TacticView")
    _mac_menu_bar_only()
    if not QSystemTrayIcon.isSystemTrayAvailable():
        print("No system tray available.", file=sys.stderr)
        return 1
    app.tacticview = TacticViewApp(app)  # keep a reference alive for the app's lifetime
    print(f"TacticView is running in the menu bar. Press {HOTKEY_LABEL} over a paused match.")
    return app.exec()
