"""Interactive subtitle refiner: edit text, speaker, and chunk boundaries."""
import argparse
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap, QKeySequence, QShortcut, QColor, QPainter, QPen, QBrush, QFont
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QSplitter, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QTextEdit, QLineEdit, QSizePolicy, QScrollArea,
    QCheckBox, QPushButton,
)

from subtitle_extractor import write_srt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VIDEO = os.path.join(SCRIPT_DIR, "work", "video.mp4")

SPEAKER_COLORS = [
    QColor(220, 80,  80),
    QColor(80,  160, 220),
    QColor(80,  200, 120),
    QColor(220, 180, 60),
    QColor(180, 80,  220),
    QColor(220, 130, 60),
    QColor(60,  200, 200),
    QColor(200, 100, 160),
]
NO_SPEAKER_COLOR = QColor(140, 140, 140)
SEEK_COLOR       = QColor(255, 255, 255)
CHUNK_HEIGHT     = 24
TIMELINE_MARGIN  = 4


def speaker_color(speaker: str | None, speaker_index: dict, *, _cache: dict = {}) -> QColor:
    if not speaker:
        return NO_SPEAKER_COLOR
    idx = speaker_index.setdefault(speaker, len(speaker_index))
    return SPEAKER_COLORS[idx % len(SPEAKER_COLORS)]


# ── Timeline widget ────────────────────────────────────────────────────────────

class TimelineWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.subtitles: list[dict] = []
        self.duration_ms: int = 1
        self.pos_ms: int = 0
        self.zoom: float = 1.0          # 1.0 = full duration fits width
        self.pan_ms: float = 0.0        # left edge in ms
        self.speaker_index: dict = {}
        self.speaker_field: str = "speaker"
        self.setMinimumHeight(CHUNK_HEIGHT + TIMELINE_MARGIN * 2)
        self.setMaximumHeight(CHUNK_HEIGHT + TIMELINE_MARGIN * 2)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._drag = False

    # ── coordinate helpers ─────────────────────────────────────────────────────

    def _visible_ms(self) -> float:
        return self.duration_ms / self.zoom

    def _ms_to_x(self, ms: float) -> float:
        return (ms - self.pan_ms) / self._visible_ms() * self.width()

    def _x_to_ms(self, x: float) -> float:
        return self.pan_ms + x / self.width() * self._visible_ms()

    def _clamp_pan(self):
        vis = self._visible_ms()
        self.pan_ms = max(0.0, min(self.pan_ms, self.duration_ms - vis))

    # ── public API ─────────────────────────────────────────────────────────────

    def set_data(self, subtitles, duration_ms, speaker_index, speaker_field="speaker"):
        self.subtitles = subtitles
        self.duration_ms = max(duration_ms, 1)
        self.speaker_index = speaker_index
        self.speaker_field = speaker_field
        self.update()

    def set_pos(self, ms: int):
        self.pos_ms = ms
        # auto-pan to keep seeker visible
        vis = self._visible_ms()
        if ms < self.pan_ms:
            self.pan_ms = float(ms)
        elif ms > self.pan_ms + vis:
            self.pan_ms = float(ms) - vis
        self._clamp_pan()
        self.update()

    # ── events ─────────────────────────────────────────────────────────────────

    def wheelEvent(self, e):
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
            pivot_ms = self._x_to_ms(e.position().x())
            self.zoom = max(1.0, min(self.zoom * factor, self.duration_ms / 100))
            self.pan_ms = pivot_ms - e.position().x() / self.width() * self._visible_ms()
        else:
            delta = self._visible_ms() * 0.1 * (-1 if e.angleDelta().y() > 0 else 1)
            self.pan_ms += delta
        self._clamp_pan()
        self.window().sync_seekbar_range()
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            ms = int(self._x_to_ms(e.position().x()))
            ms = max(0, min(ms, self.duration_ms))
            target_ms = ms
            for sub in self.subtitles:
                if sub["start_ms"] <= ms <= sub["end_ms"]:
                    target_ms = sub["start_ms"] + self.window()._one_frame_ms()
                    break
            self.window().seek_to(target_ms)

    # ── paint ──────────────────────────────────────────────────────────────────

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(30, 30, 30))
        y = TIMELINE_MARGIN
        h = CHUNK_HEIGHT
        for sub in self.subtitles:
            x0 = self._ms_to_x(sub["start_ms"])
            x1 = self._ms_to_x(sub["end_ms"])
            if x1 < 0 or x0 > self.width():
                continue
            color = speaker_color(sub.get(self.speaker_field), self.speaker_index)
            p.fillRect(int(x0), y, max(1, int(x1 - x0)), h, color)
        # seeker
        sx = int(self._ms_to_x(self.pos_ms))
        p.setPen(QPen(SEEK_COLOR, 1))
        p.drawLine(sx, 0, sx, self.height())


# ── Video label ────────────────────────────────────────────────────────────────

class VideoLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: black;")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._subtitle = ""
        self._pixmap_raw: QPixmap | None = None

    def set_frame(self, bgr: np.ndarray, subtitle: str):
        self._subtitle = subtitle
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self._pixmap_raw = QPixmap.fromImage(img)
        self._repaint()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._repaint()

    def _repaint(self):
        if self._pixmap_raw is None:
            return
        scaled = self._pixmap_raw.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        canvas = QPixmap(self.size())
        canvas.fill(Qt.GlobalColor.black)
        p = QPainter(canvas)
        ox = (self.width()  - scaled.width())  // 2
        oy = (self.height() - scaled.height()) // 2
        p.drawPixmap(ox, oy, scaled)
        if self._subtitle:
            self._draw_subtitle(p, scaled, ox, oy)
        p.end()
        self.setPixmap(canvas)

    def _draw_subtitle(self, p: QPainter, scaled: QPixmap, ox: int, oy: int):
        font = QFont("DejaVu Sans", 20, QFont.Weight.Bold)
        p.setFont(font)
        fm = p.fontMetrics()
        max_w = scaled.width() - 40
        words = self._subtitle.split()
        lines, cur = [], []
        for word in words:
            test = " ".join(cur + [word])
            if fm.horizontalAdvance(test) > max_w and cur:
                lines.append(" ".join(cur))
                cur = [word]
            else:
                cur.append(word)
        if cur:
            lines.append(" ".join(cur))
        line_h = fm.height()
        total_h = line_h * len(lines)
        y = oy + (scaled.height() - total_h) // 2
        for line in lines:
            w = fm.horizontalAdvance(line)
            x = ox + (scaled.width() - w) // 2
            p.setPen(QPen(QColor(0, 0, 0)))
            for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
                p.drawText(x + dx, y + dy + fm.ascent(), line)
            p.setPen(QPen(QColor(255, 50, 50)))
            p.drawText(x, y + fm.ascent(), line)
            y += line_h


# ── Main window ────────────────────────────────────────────────────────────────

class RefinerWindow(QMainWindow):
    def __init__(self, video_path: str, json_path: str):
        super().__init__()
        self.video_path = video_path
        self.json_path  = json_path
        self._load_json()

        self.cap = cv2.VideoCapture(video_path)
        self.fps      = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total    = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_ms = int(self.total / self.fps * 1000)
        self.pos_ms   = 0
        self._current_idx: int | None = None   # subtitle index being edited
        self._ignore_edit = False
        self._snap_undo: list[tuple] = []  # (sub_idx, 'start_ms'|'end_ms', old_val) or ('delete', sub_idx, sub_dict)

        self._cursor_pos: tuple[int, int] | None = None
        self._use_speaker_name: bool = False

        self._build_ui()
        self._build_shortcuts()
        self._update_speaker_summary()
        self.seek_to(self._data.get("last_pos_ms", 0))
        self.setWindowTitle(f"Subtitle Refiner — {os.path.basename(json_path)}")

    # ── speaker field helper ───────────────────────────────────────────────────

    def _speaker_field(self) -> str:
        return "speaker_name" if self._use_speaker_name else "speaker"

    def _get_speaker(self, sub: dict) -> str | None:
        return sub.get(self._speaker_field())

    def _on_speaker_field_toggled(self, checked: bool):
        self._use_speaker_name = checked
        self._rebuild_speaker_index()
        self._update_speaker_summary()
        self.timeline.set_data(self.subtitles, self.duration_ms, self.speaker_index, self._speaker_field())
        self._ignore_edit = True
        if self._current_idx is not None:
            self.speaker_edit.setText(self._get_speaker(self.subtitles[self._current_idx]) or "")
        self._ignore_edit = False
        self.seek_to(self.pos_ms)

    # ── data ───────────────────────────────────────────────────────────────────

    def _load_json(self):
        with open(self.json_path, encoding="utf-8") as f:
            self._data = json.load(f)
        self.subtitles: list[dict] = self._data["subtitles"]
        self.speaker_index: dict[str, int] = {}
        for sub in self.subtitles:
            sp = sub.get("speaker")
            if sp and sp not in self.speaker_index:
                self.speaker_index[sp] = len(self.speaker_index)
        self._use_speaker_name = False

    def _save(self):
        self._data["last_pos_ms"] = self.pos_ms
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        srt_path = self.json_path.rsplit(".", 1)[0] + ".srt"
        write_srt(self.subtitles, srt_path)
        print(f"Saved {self.json_path} + {srt_path}")
        self.setWindowTitle(f"Subtitle Refiner — {os.path.basename(self.json_path)}")

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(root)

        # ── left: video + seekbar + timeline ──────────────────────────────────
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(4, 4, 4, 4)
        lv.setSpacing(4)

        self.video_label = VideoLabel()
        self.video_label.setMouseTracking(True)
        self.video_label.mouseMoveEvent = self._on_video_mouse_move
        lv.addWidget(self.video_label)

        self.seekbar = QSlider(Qt.Orientation.Horizontal)
        self.seekbar.setRange(0, self.duration_ms)
        self.seekbar.valueChanged.connect(self._on_seekbar)
        lv.addWidget(self.seekbar)
        # seekbar tracks the visible window of the timeline

        self.timeline = TimelineWidget()
        self.timeline.set_data(self.subtitles, self.duration_ms, self.speaker_index, self._speaker_field())
        lv.addWidget(self.timeline)

        self.time_label = QLabel("00:00:00.000  (0.0%)  [-, -]")
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lv.addWidget(self.time_label)

        root.addWidget(left)

        # ── right: edit panel ─────────────────────────────────────────────────
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(4, 4, 4, 4)
        rv.setSpacing(6)
        right.setMinimumWidth(260)
        right.setMaximumWidth(400)

        self.boundary_preview = QLabel()
        self.boundary_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.boundary_preview.setStyleSheet("background: #111;")
        self.boundary_preview.setMinimumHeight(120)
        self.boundary_preview.setMaximumHeight(160)
        self.boundary_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        rv.addWidget(self.boundary_preview)

        rv.addWidget(QLabel("Subtitle text:"))
        self.text_edit = QTextEdit()
        self.text_edit.setMaximumHeight(120)
        self.text_edit.textChanged.connect(self._on_text_changed)
        self.text_edit.installEventFilter(self)
        rv.addWidget(self.text_edit)

        rv.addWidget(QLabel("Speaker:"))
        self.speaker_edit = QLineEdit()
        self.speaker_edit.textChanged.connect(self._on_speaker_changed)
        self.speaker_edit.returnPressed.connect(self.video_label.setFocus)
        rv.addWidget(self.speaker_edit)

        self.speaker_name_toggle = QCheckBox("Use speaker_name field")
        self.speaker_name_toggle.setChecked(False)
        self.speaker_name_toggle.toggled.connect(self._on_speaker_field_toggled)
        rv.addWidget(self.speaker_name_toggle)

        self.delete_btn = QPushButton("Delete subtitle")
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self._delete_current)
        rv.addWidget(self.delete_btn)

        rv.addWidget(QLabel("Speaker counts:"))
        self.speaker_summary = QTextEdit()
        self.speaker_summary.setReadOnly(True)
        self.speaker_summary.setMaximumHeight(160)
        rv.addWidget(self.speaker_summary)

        rv.addStretch()

        hint = QLabel(
            "N: next chunk  B: prev chunk\n"
            "Y/U: ±1s  H/J: ±1frame\n"
            "G: snap chunk end  K: snap chunk start\n"
            "M: snap nearest boundary\n"
            "Ctrl+Z: undo snap  Ctrl+S: save\n"
            "Escape: quit"
        )
        hint.setStyleSheet("color: #888; font-size: 11px;")
        rv.addWidget(hint)

        root.addWidget(right)
        root.setStretchFactor(0, 3)
        root.setStretchFactor(1, 1)

        self.resize(1280, 720)

    def _build_shortcuts(self):
        def sc(key, fn):
            QShortcut(QKeySequence(key), self).activated.connect(fn)

        sc("N",      self._hotkey_n)
        sc("B",      self._hotkey_b)
        sc("Y",      lambda: self.seek_to(self.pos_ms - 1000))
        sc("U",      lambda: self.seek_to(self.pos_ms + 1000))
        sc("H",      lambda: self.seek_to(self.pos_ms - int(1000 / self.fps)))
        sc("J",      lambda: self.seek_to(self.pos_ms + int(1000 / self.fps)))
        sc("G",      self._hotkey_g)
        sc("K",      self._hotkey_k)
        sc("M",      self._hotkey_m)
        sc("Ctrl+Z", self._hotkey_undo)
        sc("Escape", self.close)
        sc("Ctrl+S", self._save)

    # ── seeking ────────────────────────────────────────────────────────────────

    def sync_seekbar_range(self):
        tl = self.timeline
        lo = int(tl.pan_ms)
        hi = int(tl.pan_ms + tl._visible_ms())
        self.seekbar.blockSignals(True)
        self.seekbar.setRange(lo, hi)
        self.seekbar.setValue(self.pos_ms)
        self.seekbar.blockSignals(False)

    def seek_to(self, ms: int):
        ms = max(0, min(ms, self.duration_ms))
        self.pos_ms = ms
        frame_idx = int(ms / 1000 * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        sub_text = ""
        active_idx = None
        for i, sub in enumerate(self.subtitles):
            if sub["start_ms"] + self._one_frame_ms() <= ms <= sub["end_ms"]:
                sub_text = sub["text"]
                active_idx = i
                break
        if ret:
            if active_idx is not None:
                sub = self.subtitles[active_idx]
                crop = sub.get("crop_bbox") or [0, 0, 0, 0]
                ox, oy = crop[0], crop[1]
                for box in sub.get("ocr_bboxes", []):
                    pts = np.array([[int(p[0]) + ox, int(p[1]) + oy] for p in box], dtype=np.int32)
                    cv2.polylines(frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
            self.video_label.set_frame(frame, sub_text)
        self.seekbar.blockSignals(True)
        self.seekbar.setValue(ms)
        self.seekbar.blockSignals(False)
        self.timeline.set_pos(ms)
        self.sync_seekbar_range()
        self._update_time_label(ms)
        self._select_subtitle(active_idx)
        self._update_boundary_preview(ms)

    def _on_seekbar(self, val: int):
        # val is within the current visible range
        self.seek_to(val)

    def _update_time_label(self, ms: int):
        h = ms // 3_600_000
        m = (ms % 3_600_000) // 60_000
        s = (ms % 60_000) // 1000
        ms_r = ms % 1000
        pos = f"{self._cursor_pos[0]}, {self._cursor_pos[1]}" if self._cursor_pos else "-, -"
        self.time_label.setText(f"{h:02}:{m:02}:{s:02}.{ms_r:03}  ({ms / self.duration_ms * 100:.1f}%)  [{pos}]")

    def _on_video_mouse_move(self, e):
        # map widget coords to video pixel coords
        pix = self.video_label._pixmap_raw
        if pix is None:
            return
        lw, lh = self.video_label.width(), self.video_label.height()
        pw = pix.width() * lh / pix.height() if pix.width() * lh > pix.height() * lw else lw
        ph = pix.height() * lw / pix.width() if pix.width() * lh > pix.height() * lw else lh
        if pix.width() * lh <= pix.height() * lw:
            pw, ph = lw, pix.height() * lw / pix.width()
        else:
            pw, ph = pix.width() * lh / pix.height(), lh
        ox = (lw - pw) / 2
        oy = (lh - ph) / 2
        mx = (e.position().x() - ox) / pw * pix.width()
        my = (e.position().y() - oy) / ph * pix.height()
        if 0 <= mx < pix.width() and 0 <= my < pix.height():
            self._cursor_pos = (int(mx), int(my))
        else:
            self._cursor_pos = None
        self._update_time_label(self.pos_ms)

    # ── subtitle selection / editing ───────────────────────────────────────────

    def _update_boundary_preview(self, ms: int):
        ofm = self._one_frame_ms()
        preview_ms = None
        sub_text = ""
        active_sub = None
        for sub in self.subtitles:
            if sub["start_ms"] + ofm <= ms <= sub["end_ms"]:
                active_sub = sub
                break
        if active_sub is None:
            self.boundary_preview.clear()
            self.boundary_preview.setStyleSheet("background: #111;")
            return
        mid = (active_sub["start_ms"] + active_sub["end_ms"]) / 2
        if ms >= mid:
            preview_ms = ms + ofm
            label = "pos + 1f"
        else:
            preview_ms = ms - ofm
            label = "pos − 1f"
        # find what subtitle (if any) is active at preview_ms
        preview_sub = None
        for sub in self.subtitles:
            if sub["start_ms"] + ofm <= preview_ms <= sub["end_ms"]:
                preview_sub = sub
                break
        sub_text = preview_sub["text"] if preview_sub else ""
        preview_ms = max(0, min(preview_ms, self.duration_ms))
        fidx = int(preview_ms / 1000 * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = self.cap.read()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(ms / 1000 * self.fps))
        if not ret:
            return
        # draw ocr bboxes for whatever is on that frame
        if preview_sub:
            crop = preview_sub.get("crop_bbox") or [0, 0, 0, 0]
            ox, oy = crop[0], crop[1]
            for box in preview_sub.get("ocr_bboxes", []):
                pts = np.array([[int(p[0]) + ox, int(p[1]) + oy] for p in box], dtype=np.int32)
                cv2.polylines(frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(
            self.boundary_preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        canvas = QPixmap(self.boundary_preview.size())
        canvas.fill(Qt.GlobalColor.black)
        p = QPainter(canvas)
        bx = (self.boundary_preview.width()  - pix.width())  // 2
        by = (self.boundary_preview.height() - pix.height()) // 2
        p.drawPixmap(bx, by, pix)
        if sub_text:
            font = QFont("DejaVu Sans", 10, QFont.Weight.Bold)
            p.setFont(font)
            fm = p.fontMetrics()
            max_w = pix.width() - 10
            words = sub_text.split()
            lines, cur = [], []
            for word in words:
                test = " ".join(cur + [word])
                if fm.horizontalAdvance(test) > max_w and cur:
                    lines.append(" ".join(cur))
                    cur = [word]
                else:
                    cur.append(word)
            if cur:
                lines.append(" ".join(cur))
            line_h = fm.height()
            total_h = line_h * len(lines)
            ty = by + (pix.height() - total_h) // 2
            for line in lines:
                lw = fm.horizontalAdvance(line)
                tx = bx + (pix.width() - lw) // 2
                p.setPen(QPen(QColor(0, 0, 0)))
                for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
                    p.drawText(tx + dx, ty + dy + fm.ascent(), line)
                p.setPen(QPen(QColor(255, 50, 50)))
                p.drawText(tx, ty + fm.ascent(), line)
                ty += line_h
        p.end()
        self.boundary_preview.setPixmap(canvas)
        self.boundary_preview.setToolTip(label)

    def _select_subtitle(self, idx: int | None):
        if idx == self._current_idx:
            return
        self._current_idx = idx
        self._ignore_edit = True
        enabled = idx is not None
        self.text_edit.setEnabled(enabled)
        self.speaker_edit.setEnabled(enabled)
        self.delete_btn.setEnabled(enabled)
        if idx is not None:
            sub = self.subtitles[idx]
            self.text_edit.setPlainText(sub["text"])
            self.speaker_edit.setText(self._get_speaker(sub) or "")
        else:
            self.text_edit.setPlainText("")
            self.speaker_edit.setText("")
        self._ignore_edit = False

    def _delete_current(self):
        if self._current_idx is None:
            return
        idx = self._current_idx
        sub = self.subtitles[idx]
        self._snap_undo.append(("delete", idx, sub))
        self.subtitles.pop(idx)
        self._current_idx = None
        self.timeline.set_data(self.subtitles, self.duration_ms, self.speaker_index, self._speaker_field())
        self._update_speaker_summary()
        self.seek_to(self.pos_ms)
        print(f"Deleted [{idx}] '{sub['text']}'")
        self.setWindowTitle(f"Subtitle Refiner — {os.path.basename(self.json_path)} *")

    def _on_text_changed(self):
        if self._ignore_edit or self._current_idx is None:
            return
        self.subtitles[self._current_idx]["text"] = self.text_edit.toPlainText()
        self.setWindowTitle(f"Subtitle Refiner — {os.path.basename(self.json_path)} *")

    def _on_speaker_changed(self, val: str):
        if self._ignore_edit or self._current_idx is None:
            return
        self.subtitles[self._current_idx][self._speaker_field()] = val or None
        self._rebuild_speaker_index()
        self._update_speaker_summary()
        self.timeline.set_data(self.subtitles, self.duration_ms, self.speaker_index, self._speaker_field())
        self.setWindowTitle(f"Subtitle Refiner — {os.path.basename(self.json_path)} *")

    def _rebuild_speaker_index(self):
        self.speaker_index = {}
        for sub in self.subtitles:
            sp = self._get_speaker(sub)
            if sp and sp not in self.speaker_index:
                self.speaker_index[sp] = len(self.speaker_index)

    def _update_speaker_summary(self):
        counts = Counter(self._get_speaker(sub) for sub in self.subtitles if self._get_speaker(sub))
        self.speaker_summary.setPlainText(
            "\n".join(f"{sp}: {n}" for sp, n in sorted(counts.items())) or "(none)"
        )

    # ── hotkeys ────────────────────────────────────────────────────────────────

    def _one_frame_ms(self) -> int:
        return int(1000 / self.fps)

    def _hotkey_n(self):
        """Jump to current chunk's end, or next chunk's start."""
        ms = self.pos_ms
        ofm = self._one_frame_ms()
        for sub in self.subtitles:
            if sub["start_ms"] + ofm <= ms <= sub["end_ms"]:
                threshold = sub["end_ms"] - (sub["end_ms"] - sub["start_ms"]) * 0.05
                if ms >= threshold:
                    break  # treat as "at end", fall through to next chunk
                self.seek_to(sub["end_ms"])
                return
        for sub in self.subtitles:
            if sub["start_ms"] >= ms:
                self.seek_to(sub["start_ms"] + ofm)
                return

    def _hotkey_b(self):
        """Jump to current chunk's start, or previous chunk's end."""
        ms = self.pos_ms
        for sub in self.subtitles:
            if sub["start_ms"] <= ms <= sub["end_ms"]:
                threshold = sub["start_ms"] + (sub["end_ms"] - sub["start_ms"]) * 0.05
                if ms <= threshold:
                    break  # treat as "at start", fall through to prev chunk
                self.seek_to(sub["start_ms"] + self._one_frame_ms())
                return
        # find last chunk that ends before current pos
        target = None
        for sub in self.subtitles:
            if sub["end_ms"] < ms:
                target = sub
        if target is not None:
            self.seek_to(target["end_ms"])

    def _snap(self, idx: int, field: str, ms: int):
        self._snap_undo.append((idx, field, self.subtitles[idx][field]))
        if field == "start_ms":
            ms -= self._one_frame_ms()
        self.subtitles[idx][field] = ms
        self.timeline.set_data(self.subtitles, self.duration_ms, self.speaker_index, self._speaker_field())
        self.seek_to(self.pos_ms)
        print(f"Snap [{idx}] {field} = {ms} ms")
        self.setWindowTitle(f"Subtitle Refiner — {os.path.basename(self.json_path)} *")

    def _hotkey_g(self):
        """Snap end of current/last chunk to current pos."""
        ms = self.pos_ms
        target = None
        for i, sub in enumerate(self.subtitles):
            if sub["start_ms"] <= ms <= sub["end_ms"]:
                target = i
                break
        if target is None:
            for i, sub in enumerate(self.subtitles):
                if sub["end_ms"] < ms:
                    target = i
        if target is not None:
            self._snap(target, "end_ms", ms)

    def _hotkey_k(self):
        """Snap start of current/next chunk to current pos."""
        ms = self.pos_ms
        target = None
        for i, sub in enumerate(self.subtitles):
            if sub["start_ms"] <= ms <= sub["end_ms"]:
                target = i
                break
        if target is None:
            for i, sub in enumerate(self.subtitles):
                if sub["start_ms"] > ms:
                    target = i
                    break
        if target is not None:
            self._snap(target, "start_ms", ms)

    def _hotkey_m(self):
        """Snap the closest chunk boundary (any start or end) to current pos."""
        ms = self.pos_ms
        best_idx, best_field, best_dist = None, None, float("inf")
        for i, sub in enumerate(self.subtitles):
            for field in ("start_ms", "end_ms"):
                d = abs(sub[field] - ms)
                if d < best_dist:
                    best_dist, best_idx, best_field = d, i, field
        if best_idx is not None:
            self._snap(best_idx, best_field, ms)

    def _hotkey_undo(self):
        if not self._snap_undo:
            return
        entry = self._snap_undo.pop()
        if entry[0] == "delete":
            _, idx, sub = entry
            self.subtitles.insert(idx, sub)
            self._update_speaker_summary()
            print(f"Undo delete [{idx}] '{sub['text']}'")
        else:
            idx, field, old_val = entry
            self.subtitles[idx][field] = old_val
            print(f"Undo [{idx}] {field} → {old_val} ms")
        self.timeline.set_data(self.subtitles, self.duration_ms, self.speaker_index, self._speaker_field())
        self.seek_to(self.pos_ms)
        self.setWindowTitle(f"Subtitle Refiner — {os.path.basename(self.json_path)} *")

    def eventFilter(self, obj, e):
        from PyQt6.QtCore import QEvent
        if obj is self.text_edit and e.type() == QEvent.Type.KeyPress:
            if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.video_label.setFocus()
                return True
        return super().eventFilter(obj, e)

    def closeEvent(self, e):
        self.cap.release()
        super().closeEvent(e)


# ── entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Interactively refine subtitle JSON")
    parser.add_argument("video", nargs="?", default=DEFAULT_VIDEO)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    json_path = args.json or args.video.rsplit(".", 1)[0] + ".json"

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = RefinerWindow(args.video, json_path)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
