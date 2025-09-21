# ------------------- Part 1 of 10 -------------------
# AI File Finder Pro - Merged Full Feature Script (Part 1/10)
# Requirements: pip install PySide6 PyMuPDF pytesseract fuzzywuzzy python-Levenshtein
# Run: python ai_file_finder_pro.py

# Standard library
import sys
import os
import json
import threading
import time
import re
import shutil
import sqlite3
import queue
import subprocess
import platform
from pathlib import Path
from datetime import datetime
from collections import deque, defaultdict
import mimetypes
from difflib import get_close_matches

# Third-party: ML / text processing
from fuzzywuzzy import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Third-party: PDF / OCR / media
import fitz  # PyMuPDF for PDF extraction
import pytesseract  # OCR
import cv2  # OpenCV for image processing
import numpy as np
import whisper  # audio transcription (Whisper model)
import torch

# Third-party: translation
from deep_translator import GoogleTranslator  # cross-language support

# PySide6 GUI
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTextEdit,
    QPushButton, QListWidget, QLabel, QScrollArea, QFrame, QTabWidget,
    QFileDialog, QMenu, QGraphicsDropShadowEffect, QSplitter, QSizePolicy
)
from PySide6.QtGui import QFont, QKeySequence, QColor, QTextOption, QAction, QPixmap, QShortcut
from PySide6.QtCore import Qt, QPropertyAnimation, QEasingCurve, QTimer, QRect, QEvent

# File operations
from shutil import copy2, move
from PySide6.QtWidgets import QLineEdit



# ----------------- Styles -----------------
NEON_STYLE = """
QWidget { background-color:#07090b; color:#e6fbff; font-family:"Segoe UI", Roboto; font-size:12px; }
#headerLabel { color:#cfefff; font-weight:600; }
#sidebar { background: rgba(8,10,12,0.85); border-right:1px solid rgba(255,255,255,0.03); }
QPushButton.sidebar-btn { border:1px solid rgba(255,255,255,0.04); border-radius:12px; padding:8px 12px; margin:6px 4px; background:transparent; }
QPushButton.sidebar-btn:hover { background: rgba(84,222,255,0.06); }
#historyList { background:transparent; border:none; padding:6px; }
QTabWidget::pane { border:none; }
QTabBar::tab { background:transparent; padding:8px 12px; margin:2px; border-radius:12px; }
QTabBar::tab:selected { background: rgba(124,92,255,0.12); }
#infoLabel { font-size:26px; color:#54deff; font-weight:700; }
#inputBox { border:2px solid #00ffcc; border-radius:14px; padding:8px; background: rgba(255,255,255,0.01); font-size:14px; color:#00ffcc; }
#sendBtn, #addBtn, #btnTheme { border-radius:18px; background-color:#141518; color:#00ffcc; font-size:16px; padding:6px; }
#sendBtn:hover, #addBtn:hover, #btnTheme:hover { background-color:#00ffcc; color:black; }
.resultCard { border-radius:12px; padding:8px; margin:8px; background: rgba(255,255,255,0.01); }
.resultTitle { font-weight:600; }
.resultSub { color: rgba(255,255,255,0.6); font-size:11px; }
.statusLabel { color:#54deff; padding:4px; }
"""

DARK_STYLE = """
QWidget { background-color:#121212; color:#e6eef2; font-family:'Segoe UI'; font-size:12px; }
#inputBox { border:2px solid #888; border-radius:12px; padding:8px; background:#1a1a1a; color:#fff; }
#sendBtn, #addBtn, #btnTheme { background:#333; color:#fff; border-radius:14px; font-size:14px; padding:6px; }
#sendBtn:hover, #addBtn:hover, #btnTheme:hover { background:#555; color:#fff; }
"""

LIGHT_STYLE = """
QWidget { background-color:#f5f7fb; color:#121212; font-family:'Segoe UI'; font-size:12px; }
#inputBox { border:2px solid #555; border-radius:12px; padding:8px; background:#ffffff; color:#222; }
#sendBtn, #addBtn, #btnTheme { background:#e0e6f0; color:#222; border-radius:14px; font-size:14px; padding:6px; }
#sendBtn:hover, #addBtn:hover, #btnTheme:hover { background:#cbd6ea; color:#000; }
"""

# ----------------- Utilities -----------------
def add_glow(button, color=(84, 222, 255, 200)):
    effect = QGraphicsDropShadowEffect()
    effect.setBlurRadius(14)
    try:
        effect.setColor(QColor(*color))
    except Exception:
        pass
    effect.setOffset(0)
    button.setGraphicsEffect(effect)

def animate_fade_out(widget, duration=400, on_finished=None):
    anim = QPropertyAnimation(widget, b"windowOpacity")
    anim.setDuration(duration)
    anim.setStartValue(1.0)
    anim.setEndValue(0.0)
    anim.setEasingCurve(QEasingCurve.InOutQuad)
    if on_finished:
        anim.finished.connect(on_finished)
    anim.start()
    return anim

def animate_fade_in(widget, duration=400):
    widget.setWindowOpacity(0.0)
    widget.show()
    anim = QPropertyAnimation(widget, b"windowOpacity")
    anim.setDuration(duration)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setEasingCurve(QEasingCurve.InOutQuad)
    anim.start()
    return anim

def animate_slide_in_from_right(widget, distance=120, duration=420):
    geo = widget.geometry()
    start = QRect(geo.x() + distance, geo.y(), geo.width(), geo.height())
    widget.setGeometry(start)
    anim = QPropertyAnimation(widget, b"geometry")
    anim.setDuration(duration)
    anim.setStartValue(start)
    anim.setEndValue(geo)
    anim.setEasingCurve(QEasingCurve.OutCubic)
    anim.start()
    return anim

# ----------------- Chat Input -----------------
class ChatInput(QTextEdit):
    def __init__(self, max_lines=10, parent=None):
        super().__init__(parent)
        self.setObjectName("inputBox")
        self.max_lines = max_lines
        self.setPlaceholderText("Describe a file or paste a tutorial link... (Enter to send, Shift+Enter newline)")
        self.setAcceptDrops(True)
        self.setWordWrapMode(QTextOption.WrapAnywhere)
        self.textChanged.connect(self._auto_resize)
        self.setMaximumHeight(260)
        self.installEventFilter(self)

    def _auto_resize(self):
        doc = self.document()
        line_count = doc.blockCount()
        if line_count > self.max_lines:
            cursor = self.textCursor()
            cursor.movePosition(cursor.Start)
            cursor.select(cursor.LineUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()
        height = int(min(260, doc.size().height() + 18))
        self.setFixedHeight(height)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & Qt.ShiftModifier):
                parent = self.parent()
                if parent and hasattr(parent, "on_send_clicked"):
                    parent.on_send_clicked()
                    return True
        return super().eventFilter(obj, event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        for u in urls:
            p = u.toLocalFile()
            if p:
                self.append(f"[file]{p}")

# ----------------- Result Card & Center Tab -----------------
class ResultCard(QFrame):
    def __init__(self, title, subtitle, ftype="pdf", parent=None):
        super().__init__(parent)
        self.setObjectName("resultCard")
        self.setStyleSheet("padding:6px;")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._build(title, subtitle, ftype)

    def _build(self, title, subtitle, ftype):
        h = QHBoxLayout(self)
        h.setContentsMargins(8,6,8,6)
        h.setSpacing(12)
        thumb = QLabel(ftype.upper())
        thumb.setFixedSize(100,64)
        thumb.setAlignment(Qt.AlignCenter)
        thumb.setStyleSheet("background:#1b1f23; color:#54deff; border-radius:8px; font-weight:700;")
        h.addWidget(thumb)
        v = QVBoxLayout()
        lbl_title = QLabel(title)
        lbl_title.setStyleSheet("font-weight:600;")
        lbl_sub = QLabel(subtitle)
        lbl_sub.setStyleSheet("color: rgba(255,255,255,0.6); font-size:11px;")
        v.addWidget(lbl_title)
        v.addWidget(lbl_sub)
        h.addLayout(v)
        h.addStretch()
        btn_open = QPushButton("Open")
        btn_open.setFixedWidth(80)
        btn_open.clicked.connect(lambda: print(f"[Action] Open {title}"))
        add_glow(btn_open)
        h.addWidget(btn_open)

class CenterTab(QWidget):
    def __init__(self, name="Search"):
        super().__init__()
        self.name = name
        l = QVBoxLayout(self)
        l.setContentsMargins(6,6,6,6)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        container = QWidget()
        self.vbox = QVBoxLayout(container)
        self.vbox.setAlignment(Qt.AlignTop)
        self.scroll.setWidget(container)
        l.addWidget(self.scroll)

    def add_result(self, title, subtitle, ftype="pdf"):
        card = ResultCard(title, subtitle, ftype, parent=self)
        self.vbox.addWidget(card)
        animate_fade_in(card, duration=300)
        animate_slide_in_from_right(card, distance=80, duration=360)
        card.enterEvent = lambda ev, c=card: c.setStyleSheet("background: rgba(84,222,255,0.04); padding:6px; border-radius:12px;")
        card.leaveEvent = lambda ev, c=card: c.setStyleSheet("padding:6px;")

# ----------------- Part 2 -------------------

# ------------------- Part 2 of 10 -------------------
# AI File Finder Pro - Merged Full Feature Script (Part 2/10)

# ----------------- Welcome Info -----------------
class WelcomeInfo(QWidget):
    def __init__(self):
        super().__init__()
        l = QVBoxLayout(self)
        l.setAlignment(Qt.AlignCenter)
        title = QLabel("AI File Finder Pro")
        title.setObjectName("infoLabel")
        subtitle = QLabel(
            "Model: Alpha-X\nLocal • Neon Mode • Drag files or paste links below\n"
            "Your assistant for finding PDFs, images, and videos"
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: rgba(255,255,255,0.65); max-width:700px;")
        l.addWidget(title)
        l.addSpacing(6)
        l.addWidget(subtitle)

# ----------------- Pinned Folders -----------------
class PinnedFolders(QWidget):
    def __init__(self):
        super().__init__()
        l = QVBoxLayout(self)
        l.setContentsMargins(6,6,6,6)
        header = QLabel("Pinned Folders")
        header.setStyleSheet("color:#54deff; font-weight:600;")
        l.addWidget(header)
        self.list = QListWidget()
        self.list.setFixedHeight(110)
        l.addWidget(self.list)

    def add(self, path):
        self.list.addItem(path)

# ----------------- Status Tips -----------------
class StatusTips(QLabel):
    def __init__(self):
        super().__init__("Ready")
        self.setObjectName("statusLabel")
        self.setStyleSheet("color:#54deff; padding:6px;")
        self.setAlignment(Qt.AlignLeft)

    def show_tip(self, text, timeout=3000):
        self.setText(text)
        QTimer.singleShot(timeout, lambda: self.setText("Ready"))

# ----------------- Theme Manager -----------------
class ThemeManager:
    def __init__(self, app):
        self.app = app
        self.themes = {"NEON": NEON_STYLE, "DARK": DARK_STYLE, "LIGHT": LIGHT_STYLE}
        self.current = "NEON"
        self.apply(self.current)

    def apply(self, name):
        self.current = name
        self.app.setStyleSheet(self.themes.get(name, NEON_STYLE))

    def cycle(self):
        order = ["NEON", "DARK", "LIGHT"]
        idx = order.index(self.current)
        self.apply(order[(idx + 1) % len(order)])

# ----------------- Main Window -----------------
class ProMainWindow(QMainWindow):
    TABS_SAVE = "tabs.json"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI File Finder Pro")
        self.resize(1280, 820)

        # central layout
        central = QWidget()
        self.setCentralWidget(central)
        main_h = QHBoxLayout(central)
        main_h.setContentsMargins(0,0,0,0)

        # ---------------- Sidebar ----------------
        self.sidebar_frame = QWidget()
        self.sidebar_frame.setObjectName("sidebar")
        self.sidebar_frame.setFixedWidth(300)
        sidebar_layout = QVBoxLayout(self.sidebar_frame)
        sidebar_layout.setContentsMargins(12,12,12,12)
        header_lbl = QLabel("AI File Finder Pro")
        header_lbl.setObjectName("headerLabel")
        contact_lbl = QLabel("Owner: Your Name\ncontact@example.com")
        contact_lbl.setStyleSheet("color:rgba(255,255,255,0.65); font-size:11px;")
        sidebar_layout.addWidget(header_lbl)
        sidebar_layout.addWidget(contact_lbl)
        sidebar_layout.addSpacing(6)

        # Feature buttons
        btn_row = QHBoxLayout()
        self.btnSearch = QPushButton("Search")
        self.btnFav = QPushButton("Favorites")
        self.btnRecent = QPushButton("Recent")
        for b in (self.btnSearch, self.btnFav, self.btnRecent):
            b.setObjectName("sidebar-btn")
            b.setCursor(Qt.PointingHandCursor)
            btn_row.addWidget(b)
        sidebar_layout.addLayout(btn_row)
        sidebar_layout.addSpacing(6)

        # Pinned folders + history
        self.pinned = PinnedFolders()
        sidebar_layout.addWidget(self.pinned)
        history_lbl = QLabel("History")
        history_lbl.setStyleSheet("color:rgba(255,255,255,0.8); font-weight:600;")
        sidebar_layout.addWidget(history_lbl)
        self.history_list = QListWidget()
        self.history_list.setObjectName("historyList")
        sidebar_layout.addWidget(self.history_list, stretch=1)
        sidebar_layout.addSpacing(6)
        self.sidebar_status = QLabel("Local • No index yet")
        self.sidebar_status.setStyleSheet("color: rgba(255,255,255,0.45); font-size:11px;")
        sidebar_layout.addWidget(self.sidebar_status)

        # ---------------- Center ----------------
        center_frame = QWidget()
        center_layout = QVBoxLayout(center_frame)
        center_layout.setContentsMargins(10,10,10,10)
        center_layout.setSpacing(8)

        # Toolbar
        toolbar = QHBoxLayout()
        self.summary_lbl = QLabel("Ready — type a query or paste a tutorial link below")
        self.summary_lbl.setStyleSheet("color: rgba(255,255,255,0.6);")
        toolbar.addWidget(self.summary_lbl)
        toolbar.addStretch()
        self.btnTheme = QPushButton("Theme")
        self.btnTheme.setObjectName("btnTheme")
        self.btnTheme.setCursor(Qt.PointingHandCursor)
        toolbar.addWidget(self.btnTheme)
        center_layout.addLayout(toolbar)

        # Welcome + tabs
        self.welcome = WelcomeInfo()
        center_layout.addWidget(self.welcome, stretch=1)
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.tabCloseRequested.connect(self.on_tab_close)
        self.tabs.hide()
        center_layout.addWidget(self.tabs, stretch=1)

        # Input row (bottom)
        input_row = QHBoxLayout()
        input_row.setContentsMargins(0,0,0,0)
        self.btnAdd = QPushButton("+")
        self.btnAdd.setObjectName("addBtn")
        self.btnAdd.setFixedSize(36,36)
        self.btnAdd.setCursor(Qt.PointingHandCursor)
        self.input = ChatInput(max_lines=10, parent=self)
        self.btnSend = QPushButton("\u27A4")  # arrow
        self.btnSend.setObjectName("sendBtn")
        self.btnSend.setFixedSize(46,36)
        self.btnSend.setCursor(Qt.PointingHandCursor)
        input_row.addWidget(self.btnAdd)
        input_row.addWidget(self.input, stretch=1)
        input_row.addWidget(self.btnSend)
        center_layout.addLayout(input_row)

        # Status tips
        self.status = StatusTips()
        center_layout.addWidget(self.status)

        # Splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.sidebar_frame)
        splitter.addWidget(center_frame)
        splitter.setStretchFactor(1,1)
        main_h.addWidget(splitter)

        # Theme and polish
        self.theme_manager = ThemeManager(QApplication.instance())
        self.theme_manager.apply("NEON")
        add_glow(self.btnSend)
        add_glow(self.btnAdd)
        add_glow(self.btnTheme)

        # Signals
        self.btnSend.clicked.connect(self.on_send_clicked)
        self.btnAdd.clicked.connect(lambda: self.add_tab(f"Search {self.tabs.count()+1}"))
        self.btnTheme.clicked.connect(self.theme_manager.cycle)
        self.history_list.customContextMenuRequested.connect(self.open_history_context)
        self.history_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.history_list.itemClicked.connect(self.on_history_item_click)
        self.input.textChanged.connect(self._do_nothing_on_type)

        # Shortcuts
        QShortcut(QKeySequence("Ctrl+K"), self, self.focus_input)
        QShortcut(QKeySequence("Ctrl+N"), self, lambda: self.add_tab(f"Search {self.tabs.count()+1}"))
        QShortcut(QKeySequence("Ctrl+W"), self, self.close_current_tab)
        QShortcut(QKeySequence("Ctrl+O"), self, self.on_add_clicked)

        # Internal state
        self._first_input_done = False
        self.index_ready = False

        # Restore tabs
        self.load_tabs()

    # ---------------- Small UI Handlers ----------------
    def focus_input(self):
        self.input.setFocus()

    def _do_nothing_on_type(self):
        pass

    # ---------------- Tabs ----------------
    def add_tab(self, name="Search"):
        tab = CenterTab(name)
        idx = self.tabs.addTab(tab, name)
        self.tabs.setCurrentIndex(idx)
        animate_fade_in(tab, duration=420)
        self.save_tabs()
        return tab

# ----------------- Part 3 -------------------

# ------------------- Part 3 of 10 -------------------
# AI File Finder Pro - Merged Full Feature Script (Part 3/10)

    # ---------------- Tab Closing ----------------
    def on_tab_close(self, index):
        widget = self.tabs.widget(index)
        if widget:
            def remove_it():
                try:
                    self.tabs.removeTab(index)
                except Exception:
                    pass
                try:
                    widget.deleteLater()
                except Exception:
                    pass
                self.save_tabs()
                if self.tabs.count() == 0:
                    self.welcome.show()
                    animate_fade_in(self.welcome, duration=300)

            animate_fade_out(widget, duration=260, on_finished=remove_it)

    def close_current_tab(self):
        idx = self.tabs.currentIndex()
        if idx >= 0:
            self.on_tab_close(idx)

    # ---------------- Save / Load Tabs ----------------
    def save_tabs(self):
        try:
            names = [self.tabs.tabText(i) for i in range(self.tabs.count())]
            with open(self.TABS_SAVE, "w", encoding="utf-8") as f:
                json.dump(names, f)
        except Exception as e:
            print("Save tabs failed:", e)

    def load_tabs(self):
        try:
            if os.path.exists(self.TABS_SAVE):
                with open(self.TABS_SAVE, "r", encoding="utf-8") as f:
                    names = json.load(f)
                if names:
                    self.tabs.show()
                    for n in names:
                        self.add_tab(n)
        except Exception as e:
            print("Load tabs failed:", e)

    # ---------------- Add / Send Logic ----------------
    def on_add_clicked(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add files", os.path.expanduser("~"))
        if files:
            for f in files:
                self.history_list.addItem(f"[added] {os.path.basename(f)}")
                # Optional: integrate with core indexer here
                # self.core.add_file(f)
            self.status.show_tip(f"{len(files)} file(s) added")
            self.save_tabs()

    def on_send_clicked(self):
        text = self.input.toPlainText().strip()
        if not text:
            return

        if not self._first_input_done:
            self._first_input_done = True
            try:
                animate_fade_out(self.welcome, duration=360)
            except Exception:
                pass
            self.welcome.hide()
            self.tabs.show()
            self.tabs.setTabsClosable(True)
            self.tabs.tabCloseRequested.connect(self.on_tab_close)
            self.add_tab("Search")
            self.status.show_tip("First query detected — UI ready")

        cur = self.tabs.currentWidget()
        if isinstance(cur, CenterTab):
            # Placeholder for Core Search & Semantic Search
            # You can replace below with AI/semantic embedding search logic
            cur.add_result("You asked:", text, "txt")
            # Example: results = self.core.search(text)

        self.history_list.addItem(text)
        self.input.clear()
        self.save_tabs()

    # ---------------- History Context Menu ----------------
    def open_history_context(self, pos):
        item = self.history_list.itemAt(pos)
        menu = QMenu()
        if item:
            action_repeat = QAction("Repeat Search", self)
            action_delete = QAction("Delete", self)
            action_open_folder = QAction("Open Containing Folder", self)
            menu.addAction(action_repeat)
            menu.addAction(action_delete)
            menu.addSeparator()
            menu.addAction(action_open_folder)
            action = menu.exec(self.history_list.mapToGlobal(pos))
            if action == action_repeat:
                self.input.setPlainText(item.text())
                self.focus_input()
            elif action == action_delete:
                row = self.history_list.row(item)
                self.history_list.takeItem(row)
            elif action == action_open_folder:
                # Placeholder for opening containing folder
                self.status.show_tip("Open folder: not implemented")
        else:
            action_clear = QAction("Clear History", self)
            menu.addAction(action_clear)
            act = menu.exec(self.history_list.mapToGlobal(pos))
            if act == action_clear:
                self.history_list.clear()

    def on_history_item_click(self, item):
        if item:
            self.input.setPlainText(item.text())
            self.focus_input()

# ----------------- Core Manager Placeholder -----------------
class FileManager:
    """Core file indexing, search, semantic search placeholder."""
    def __init__(self):
        self.index = []  # Placeholder for indexed files
        self.embeddings = {}  # filename -> vector embedding

    def add_file(self, path):
        self.index.append(path)
        # Placeholder: compute embedding for semantic search
        self.embeddings[path] = self.compute_embedding(path)

    def compute_embedding(self, path):
        # Placeholder for AI embedding computation
        return [0.0] * 768  # dummy vector

    def search(self, query, filters=None, fuzzy=False):
        # Placeholder for hybrid keyword + semantic search
        results = []
        for f in self.index:
            if query.lower() in os.path.basename(f).lower():
                results.append(f)
        return results

# ----------------- AI Manager Placeholder -----------------
class AIManager:
    """Handles AI-related tasks like summaries, auto-tagging, Q&A."""
    def summarize(self, text):
        return "Summary: " + text[:120] + "..."

    def auto_tag(self, filepath):
        return ["AI-generated", "tag"]

# ----------------- Media Manager Placeholder -----------------
class MediaBatchProcessor:
    """Handles video/image thumbnails, OCR, transcription."""
    def __init__(self, files=[]):
        self.files = files

    def generate_thumbnail(self, file):
        return None  # Placeholder

    def ocr_image(self, file):
        return "Extracted text"

# ----------------- Cloud Manager Placeholder -----------------
class CloudManager:
    """Optional cloud sync."""
    def __init__(self):
        self.synced_files = []

# ----------------- Security Manager Placeholder -----------------
class SecurityManager:
    """Handles secure delete, encrypted index."""
    def secure_delete(self, file):
        print(f"Securely deleting {file}")

# ------------------- Part 4 of 10 -------------------
# AI File Finder Pro - Merged Full Feature Script (Part 4/10)

# ----------------- Hybrid Search Engine -----------------


class SearchEngine:
    """Hybrid Keyword + Semantic + Fuzzy + Regex + Boolean search."""
    def __init__(self, file_manager: FileManager):
        self.core = file_manager
        self.recent_queries = []  # stores last N queries
        self.max_recent = 50
        self.hot_cache = {}  # cache frequent queries

    def add_recent(self, query):
        if query in self.recent_queries:
            self.recent_queries.remove(query)
        self.recent_queries.insert(0, query)
        if len(self.recent_queries) > self.max_recent:
            self.recent_queries.pop()

    def search(self, query, filters=None, fuzzy=False):
        """
        Perform hybrid search:
        - Exact filename search (filename:xxx)
        - Keyword + semantic search
        - Cross-language understanding (placeholder)
        - Fuzzy search
        - Regex & Boolean operators
        """
        self.add_recent(query)

        # Quick hot cache lookup
        if query in self.hot_cache:
            return self.hot_cache[query]

        results = []

        # --- Filename search ---
        filename_match = re.match(r"filename:(.+)", query, re.I)
        if filename_match:
            fname = filename_match.group(1).strip().lower()
            for f in self.core.index:
                if fname in os.path.basename(f).lower():
                    results.append(f)
            self.hot_cache[query] = results
            return results

        # --- Boolean operators ---
        boolean_ops = re.split(r"\s+(AND|OR|NOT)\s+", query, flags=re.I)
        # Placeholder: only naive implementation
        keywords = [t for t in boolean_ops if t.upper() not in ("AND", "OR", "NOT")]

        # --- Keyword search ---
        for f in self.core.index:
            fname = os.path.basename(f).lower()
            if all(k.lower() in fname for k in keywords):
                results.append(f)

        # --- Semantic search (placeholder) ---
        # Compare query embedding with file embeddings
        query_vector = [0.0] * 768  # dummy vector
        for f, emb in self.core.embeddings.items():
            score = self._cosine_similarity(query_vector, emb)
            if score > 0.5:
                if f not in results:
                    results.append(f)

        # --- Fuzzy search placeholder ---
        if fuzzy:
            for f in self.core.index:
                if self._fuzzy_match(query.lower(), os.path.basename(f).lower()):
                    if f not in results:
                        results.append(f)

        # Apply filters
        results = self.apply_filters(results, filters)

        # Cache result
        self.hot_cache[query] = results
        return results

    def _cosine_similarity(self, v1, v2):
        # Placeholder cosine similarity
        return 0.7 if v1 and v2 else 0.0

    def _fuzzy_match(self, query, target):
        # Placeholder: simple edit distance or partial match
        return query in target

    def apply_filters(self, files, filters=None):
        if not filters:
            return files
        res = []
        for f in files:
            try:
                stat = os.stat(f)
                ext = Path(f).suffix.lower()
                include = True
                # Filter by extension
                if "ext" in filters and filters["ext"]:
                    include &= ext in filters["ext"]
                # Filter by size
                if "min_size" in filters:
                    include &= stat.st_size >= filters["min_size"]
                if "max_size" in filters:
                    include &= stat.st_size <= filters["max_size"]
                # Filter by last modified
                if "modified_after" in filters:
                    include &= stat.st_mtime >= filters["modified_after"].timestamp()
                if "modified_before" in filters:
                    include &= stat.st_mtime <= filters["modified_before"].timestamp()
                if include:
                    res.append(f)
            except Exception:
                continue
        return res

# ----------------- Snippet & Preview Generation -----------------
class PreviewGenerator:
    """Generates text snippets, PDF previews, thumbnails for media."""
    def __init__(self):
        self.cache = {}  # file -> preview

    def get_snippet(self, filepath, max_lines=5):
        if filepath in self.cache:
            return self.cache[filepath]
        snippet = ""
        try:
            if filepath.lower().endswith((".txt", ".md", ".py")):
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f):
                        snippet += line
                        if i+1 >= max_lines:
                            break
            elif filepath.lower().endswith(".pdf"):
                # Placeholder for PDF preview
                snippet = "[PDF preview placeholder]"
        except Exception as e:
            snippet = "[Error reading file]"
        self.cache[filepath] = snippet
        return snippet

    def get_thumbnail(self, filepath):
        # Placeholder: generate thumbnails for images/videos
        return None

# ----------------- Integration with Main Window -----------------
# Update on_send_clicked to utilize SearchEngine & PreviewGenerator
def patched_on_send_clicked(self):
    text = self.input.toPlainText().strip()
    if not text:
        return

    if not self._first_input_done:
        self._first_input_done = True
        try:
            animate_fade_out(self.welcome, duration=360)
        except Exception:
            pass
        self.welcome.hide()
        self.tabs.show()
        self.tabs.setTabsClosable(True)
        self.tabs.tabCloseRequested.connect(self.on_tab_close)
        self.add_tab("Search")
        self.status.show_tip("First query detected — UI ready")

    cur_tab = self.tabs.currentWidget()
    if isinstance(cur_tab, CenterTab):
        engine = SearchEngine(self.core)
        preview_gen = PreviewGenerator()
        results = engine.search(text, fuzzy=True)

        for f in results:
            snippet = preview_gen.get_snippet(f)
            cur_tab.add_result(os.path.basename(f), snippet, Path(f).suffix[1:] or "file")

    self.history_list.addItem(text)
    self.input.clear()
    self.save_tabs()

# Patch the MainWindow method
ProMainWindow.on_send_clicked = patched_on_send_clicked

# ------------------- Part 5 of 10 -------------------
# AI File Finder Pro - Merged Full Feature Script (Part 5/10)



# ----------------- File Operations -----------------
class FileManager:
    """Handles file operations and metadata."""
    def __init__(self):
        self.index = []  # List of all indexed files
        self.embeddings = {}  # Placeholder for semantic embeddings
        self.tags = {}  # filepath -> set(tags)
        self.favorites = set()
        self.history = deque(maxlen=1000)
        self.undo_stack = deque(maxlen=50)

    def add_file(self, path):
        if path not in self.index and os.path.exists(path):
            self.index.append(path)
            self.history.appendleft(("add", path))

    def open_file(self, path):
        if os.path.exists(path):
            if sys.platform.startswith("win"):
                os.startfile(path)
            elif sys.platform.startswith("darwin"):
                subprocess.run(["open", path])
            else:
                subprocess.run(["xdg-open", path])

    def open_containing_folder(self, path):
        folder = os.path.dirname(path)
        if os.path.exists(folder):
            if sys.platform.startswith("win"):
                subprocess.run(["explorer", folder])
            elif sys.platform.startswith("darwin"):
                subprocess.run(["open", folder])
            else:
                subprocess.run(["xdg-open", folder])

    def copy_file(self, src, dst):
        shutil.copy2(src, dst)
        self.undo_stack.append(("copy", src, dst))

    def move_file(self, src, dst):
        shutil.move(src, dst)
        self.undo_stack.append(("move", src, dst))

    def rename_file(self, src, new_name):
        folder = os.path.dirname(src)
        dst = os.path.join(folder, new_name)
        shutil.move(src, dst)
        self.undo_stack.append(("rename", src, dst))
        return dst

    def delete_file(self, path, secure=False):
        if os.path.exists(path):
            if secure:
                # Overwrite file for secure delete
                with open(path, "ba+") as f:
                    length = f.tell()
                    f.seek(0)
                    f.write(b"\x00" * length)
            os.remove(path)
            self.undo_stack.append(("delete", path))

    def undo_last(self):
        if not self.undo_stack:
            return
        op = self.undo_stack.pop()
        try:
            if op[0] == "copy":
                os.remove(op[2])
            elif op[0] == "move":
                shutil.move(op[2], op[1])
            elif op[0] == "rename":
                shutil.move(op[2], op[1])
            elif op[0] == "delete":
                self.add_file(op[1])
        except Exception as e:
            print("Undo failed:", e)

# ----------------- Favorites & Pin -----------------
class FavoritesManager:
    def __init__(self, file_manager: FileManager):
        self.fm = file_manager
        self.fav_list = QListWidget()

    def add_favorite(self, path):
        if path not in self.fm.favorites:
            self.fm.favorites.add(path)
            self.fav_list.addItem(path)

    def remove_favorite(self, path):
        if path in self.fm.favorites:
            self.fm.favorites.remove(path)
            items = self.fav_list.findItems(path, Qt.MatchExactly)
            for item in items:
                self.fav_list.takeItem(self.fav_list.row(item))

# ----------------- Batch Actions -----------------
class BatchProcessor:
    """Performs batch operations on multiple selected files."""
    def __init__(self, file_manager: FileManager):
        self.fm = file_manager

    def batch_delete(self, files, secure=False):
        for f in files:
            self.fm.delete_file(f, secure=secure)

    def batch_move(self, files, dest_folder):
        for f in files:
            self.fm.move_file(f, os.path.join(dest_folder, os.path.basename(f)))

    def batch_copy(self, files, dest_folder):
        for f in files:
            self.fm.copy_file(f, os.path.join(dest_folder, os.path.basename(f)))

    def batch_tag(self, files, tags):
        for f in files:
            if f not in self.fm.tags:
                self.fm.tags[f] = set()
            self.fm.tags[f].update(tags)

# ----------------- Smart Folders & Saved Queries -----------------
class SmartFolderManager:
    """Virtual folders populated by rules or saved queries."""
    def __init__(self, file_manager: FileManager):
        self.fm = file_manager
        self.folders = {}  # name -> lambda filter

    def add_smart_folder(self, name, filter_func):
        self.folders[name] = filter_func

    def remove_smart_folder(self, name):
        if name in self.folders:
            del self.folders[name]

    def get_contents(self, name):
        if name not in self.folders:
            return []
        filter_func = self.folders[name]
        return [f for f in self.fm.index if filter_func(f)]

class SavedQueryManager:
    """Store user queries and reuse them."""
    def __init__(self):
        self.saved_queries = {}  # name -> query string

    def save_query(self, name, query):
        self.saved_queries[name] = query

    def delete_query(self, name):
        if name in self.saved_queries:
            del self.saved_queries[name]

    def get_query(self, name):
        return self.saved_queries.get(name)

# ----------------- Integration with GUI -----------------
def patched_on_history_item_click(self, item):
    """When history item clicked, run search with that query."""
    if item:
        query = item.text()
        self.input.setPlainText(query)
        self.focus_input()
        # Auto-trigger search
        self.on_send_clicked()

ProMainWindow.on_history_item_click = patched_on_history_item_click

# Add Favorites tab to UI
def add_favorites_tab(self):
    fav_tab = QWidget()
    layout = QVBoxLayout(fav_tab)
    self.fav_mgr = FavoritesManager(self.core)
    layout.addWidget(self.fav_mgr.fav_list)
    idx = self.tabs.addTab(fav_tab, "Favorites")
    self.tabs.setCurrentIndex(idx)

ProMainWindow.add_favorites_tab = add_favorites_tab

# Smart folders integration placeholder
def add_smart_folder_tab(self, name, filter_func):
    sf_tab = CenterTab(name)
    layout = QVBoxLayout(sf_tab)
    items = [os.path.basename(f) for f in self.sm_mgr.get_contents(name)]
    for it in items:
        sf_tab.add_result(it, "[Smart Folder]", "file")
    idx = self.tabs.addTab(sf_tab, name)
    self.tabs.setCurrentIndex(idx)

ProMainWindow.add_smart_folder_tab = add_smart_folder_tab

# Initialize managers in MainWindow
def init_extra_managers(self):
    self.core = FileManager()
    self.batch_proc = BatchProcessor(self.core)
    self.sm_mgr = SmartFolderManager(self.core)
    self.saved_queries = SavedQueryManager()
    self.add_favorites_tab()  # add initial favorites tab

ProMainWindow.init_extra_managers = init_extra_managers

# Create a subclass that extends ProMainWindow
class ProMainWindowExtended(ProMainWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)  # calls the original constructor safely
        self.init_extra_managers()

# Use this subclass
window = ProMainWindowExtended()


# ------------------- Part 6 of 10 -------------------
# AI File Finder Pro - Merged Full Feature Script (Part 6/10)



# ----------------- AI Manager -----------------
class AIManager:
    """Handles AI-powered features: summaries, auto-tagging, Q&A, OCR, etc."""
    def __init__(self):
        self.model_summary = None  # placeholder for text summarization model
        self.model_embeddings = None  # placeholder for semantic embeddings
        self.whisper_model = whisper.load_model("base")  # load whisper for audio transcription
        self.tesseract_path = pytesseract.pytesseract.tesseract_cmd  # ensure correct path

    # ----------------- Smart Summaries -----------------
    def summarize_pdf(self, pdf_path, max_sentences=5):
        """Extract text and summarize the document."""
        if not os.path.exists(pdf_path):
            return "File not found."
        text = ""
        try:
            doc = fitz.open(pdf_path)
            for page in doc:
                text += page.get_text()
        except Exception as e:
            return f"Error reading PDF: {e}"
        # Placeholder summary: return first few sentences
        sentences = text.split(". ")
        summary = ". ".join(sentences[:max_sentences]) + "..."
        return summary

    def summarize_text(self, text, max_sentences=5):
        sentences = text.split(". ")
        return ". ".join(sentences[:max_sentences]) + "..."

    # ----------------- Auto-tagging -----------------
    def generate_tags(self, text, max_tags=5):
        words = text.split()
        freq = {}
        for w in words:
            w = w.lower().strip(",.!?()[]{}")
            if len(w) > 3:
                freq[w] = freq.get(w, 0) + 1
        tags = sorted(freq, key=freq.get, reverse=True)[:max_tags]
        return tags

    # ----------------- OCR -----------------
    def extract_text_from_image(self, image_path):
        if not os.path.exists(image_path):
            return ""
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray)
        return text

    # ----------------- AI Q&A -----------------
    def answer_question_pdf(self, pdf_path, question):
        """Simplified: finds pages containing keywords from question"""
        if not os.path.exists(pdf_path):
            return "File not found."
        text = ""
        try:
            doc = fitz.open(pdf_path)
            for i, page in enumerate(doc):
                page_text = page.get_text()
                if any(word.lower() in page_text.lower() for word in question.split()):
                    text += f"Page {i+1}: {page_text[:200]}...\n"
        except Exception as e:
            return f"Error: {e}"
        return text or "No relevant content found."

    # ----------------- Audio Transcription -----------------
    def transcribe_audio(self, audio_path):
        if not os.path.exists(audio_path):
            return ""
        result = self.whisper_model.transcribe(audio_path)
        return result.get("text", "")

    # ----------------- Video Frame Extraction & Object Detection -----------------
    def extract_video_frames(self, video_path, interval=30):
        """Extract frames every 'interval' frames"""
        if not os.path.exists(video_path):
            return []
        cap = cv2.VideoCapture(video_path)
        frames = []
        count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if count % interval == 0:
                frames.append(frame)
            count += 1
        cap.release()
        return frames

    def detect_objects_in_image(self, image_path, model=None):
        """Placeholder: returns list of detected objects"""
        # TODO: integrate pre-trained YOLO or TorchVision model
        return ["cat", "dog"]  # placeholder

# ----------------- Media Processor -----------------
class MediaBatchProcessor:
    """Handles batch processing of images, videos, audio"""
    def __init__(self, files):
        self.files = files
        self.ai = AIManager()

    def batch_transcribe_audio(self):
        results = {}
        for f in self.files:
            if f.lower().endswith((".mp3", ".wav", ".m4a")):
                results[f] = self.ai.transcribe_audio(f)
        return results

    def batch_summarize_pdf(self):
        results = {}
        for f in self.files:
            if f.lower().endswith(".pdf"):
                results[f] = self.ai.summarize_pdf(f)
        return results

    def batch_extract_ocr(self):
        results = {}
        for f in self.files:
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
                results[f] = self.ai.extract_text_from_image(f)
        return results

# ----------------- Integration into GUI -----------------
def run_ai_summary_on_tab(self, tab: CenterTab):
    cur_widget = tab
    if isinstance(cur_widget, CenterTab):
        for f in self.core.index:
            if f.lower().endswith(".pdf"):
                summary = self.ai.summarize_pdf(f)
                cur_widget.add_result(f"{os.path.basename(f)} (Summary)", summary, "pdf")

ProMainWindow.run_ai_summary_on_tab = run_ai_summary_on_tab

# ----------------- Hook AI Manager -----------------
def init_ai_manager(self):
    if not hasattr(self, "ai"):
        self.ai = AIManager()

ProMainWindow.init_ai_manager = init_ai_manager

# ----------------- Auto-tagging integration -----------------
def auto_tag_file(self, path):
    if hasattr(self, "ai"):
        tags = self.ai.generate_tags(path)
        if path not in self.core.tags:
            self.core.tags[path] = set()
        self.core.tags[path].update(tags)

ProMainWindow.auto_tag_file = auto_tag_file

# ----------------- OCR integration -----------------
def run_ocr_on_file(self, path):
    if hasattr(self, "ai"):
        return self.ai.extract_text_from_image(path)
    return ""

ProMainWindow.run_ocr_on_file = run_ocr_on_file

# ----------------- Audio transcription integration -----------------
def transcribe_audio_file(self, path):
    if hasattr(self, "ai"):
        return self.ai.transcribe_audio(path)
    return ""

ProMainWindow.transcribe_audio_file = transcribe_audio_file

# ----------------- Video frame preview integration -----------------
def preview_video_frames(self, path, interval=30):
    if hasattr(self, "ai"):
        return self.ai.extract_video_frames(path, interval)
    return []

ProMainWindow.preview_video_frames = preview_video_frames

# ----------------- Object detection integration -----------------
def detect_objects_in_media(self, path):
    if hasattr(self, "ai"):
        return self.ai.detect_objects_in_image(path)
    return []

ProMainWindow.detect_objects_in_media = detect_objects_in_media

# ----------------- Hook into Add/Send -----------------
original_on_send_clicked = ProMainWindow.on_send_clicked
def enhanced_on_send_clicked(self):
    original_on_send_clicked(self)
    # Run AI tagging on new history item
    item_text = self.history_list.item(self.history_list.count()-1).text()
    self.auto_tag_file(item_text)
ProMainWindow.on_send_clicked = enhanced_on_send_clicked

 # ------------------- Part 7 of 10 -------------------
# AI File Finder Pro - Search Engine & Conversational Feedback



# ----------------- Core Search Engine -----------------
class SearchEngine:
    """Handles keyword + semantic + fuzzy + regex + cross-language search."""

    def __init__(self, index=None):
        self.index = index or []  # list of file metadata dicts {'path':..., 'content':..., 'tags':...}
        self.translator = GoogleTranslator(source='auto', target='en')
        self.cache = {}  # hot cache for frequent queries

        # TF-IDF for semantic search
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = None
        self.contents = []

        # threading queue for async processing
        self.queue = queue.Queue()
        self.running = False

    # ----------------- Indexing -----------------
    def build_index(self, files):
        self.index = []
        self.contents = []
        for f in files:
            text_content = self.extract_content(f)
            self.index.append({'path': f, 'content': text_content, 'tags': set()})
            self.contents.append(text_content)
        if self.contents:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.contents)

    def extract_content(self, path):
        """Extract text content from file for semantic search."""
        ext = Path(path).suffix.lower()
        if ext == ".pdf":
            try:
                doc = fitz.open(path)
                text = ""
                for page in doc:
                    text += page.get_text()
                return text
            except Exception:
                return ""
        elif ext in [".txt", ".md", ".csv"]:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return f.read()
            except:
                return ""
        elif ext in [".png", ".jpg", ".jpeg"]:
            return self.ai.extract_text_from_image(path) if hasattr(self, "ai") else ""
        else:
            return ""

    # ----------------- Search -----------------
def search(self, query, top_k=10):
        """Return ranked results."""
        if not query.strip():
            return []

        # Check hot cache
        if query in self.cache:
            return self.cache[query]

        # Preprocess: translate query to English if non-English
        try:
            query_en = self.translator.translate(query)  # deep-translator returns string
        except Exception as e:
            print("Translation failed:", e)
            query_en = query

        results = []

        for i, doc in enumerate(self.index):
            score = 0

            # Keyword match
            if re.search(re.escape(query), doc['content'], re.IGNORECASE):
                score += 2

            # Fuzzy match
            match_ratio = fuzz.partial_ratio(query.lower(), doc['content'].lower())
            score += match_ratio / 100

            # Semantic similarity
            if self.tfidf_matrix is not None:
                query_vec = self.vectorizer.transform([query_en])
                sim = cosine_similarity(query_vec, self.tfidf_matrix[i])
                score += sim[0][0] * 2

            # Exact filename search
            if f"filename:{Path(doc['path']).stem.lower()}" in query.lower():
                score += 5

            results.append((score, doc))

        results = sorted(results, key=lambda x: x[0], reverse=True)[:top_k]
        self.cache[query] = results
        return results

# ----------------- Conversational Thread -----------------
def process_query_async(window: ProMainWindow, query: str):
    """Runs the search in a background thread and updates tab results."""
    tab = window.tabs.currentWidget()
    if not isinstance(tab, CenterTab):
        return

    # Immediate AI reply
    tab.add_result("AI", "Processing your request… 🔄", "txt")

    def worker():
        se = window.core.search_engine
        results = se.search(query)
        time.sleep(0.5)  # simulate processing delay
        # Remove the placeholder
        tab.vbox.itemAt(tab.vbox.count() - 1).widget().deleteLater()
        # Add actual results
        for score, doc in results:
            snippet = doc['content'][:200].replace("\n", " ") + "..."
            tab.add_result(Path(doc['path']).name, snippet, Path(doc['path']).suffix[1:])
            window.auto_tag_file(doc['path'])
        # Status tip
        window.status.show_tip(f"{len(results)} result(s) found for '{query}'")

    threading.Thread(target=worker, daemon=True).start()

ProMainWindow.process_query_async = process_query_async

# ----------------- Hook search engine into GUI -----------------
def init_search_engine(self):
    if not hasattr(self, "core"):
        self.core = type("Core", (), {})()
    if not hasattr(self.core, "search_engine"):
        self.core.search_engine = SearchEngine()
    if not hasattr(self.core, "index"):
        self.core.index = []  # list of file paths
    if not hasattr(self, "ai"):
        self.init_ai_manager()

ProMainWindow.init_search_engine = init_search_engine

# ----------------- Override Send Clicked -----------------
original_on_send_clicked = ProMainWindow.on_send_clicked
def enhanced_on_send_clicked_with_ai(self):
    text = self.input.toPlainText().strip()
    if not text:
        return
    # First call original logic (adds to history)
    original_on_send_clicked(self)
    # Then async search
    self.process_query_async(text)

ProMainWindow.on_send_clicked = enhanced_on_send_clicked_with_ai

# ----------------- Quick global search -----------------
def add_files_to_index(self, files):
    """Add files to core index and AI search engine."""
    self.core.index.extend(files)
    if hasattr(self.core, "search_engine"):
        self.core.search_engine.build_index(self.core.index)

ProMainWindow.add_files_to_index = add_files_to_index

# ------------------- Part 8 of 10 -------------------
# Result previews, thumbnails, filters, and recent searches



# ----------------- Result Preview Utilities -----------------
def generate_snippet(content, query, radius=50):
    """Return a small snippet around the first match of the query."""
    idx = content.lower().find(query.lower())
    if idx == -1:
        return content[:radius*2] + "..."
    start = max(0, idx - radius)
    end = min(len(content), idx + len(query) + radius)
    snippet = content[start:end]
    return "..." + snippet.replace("\n"," ") + "..."

def generate_thumbnail(path):
    """Return QPixmap for image/video thumbnail (lazy)."""  
    ext = Path(path).suffix.lower()
    if ext in [".png", ".jpg", ".jpeg", ".bmp", ".gif"]:
        pix = QPixmap(path)
        return pix.scaled(120, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    elif ext in [".mp4", ".avi", ".mov", ".mkv"]:
        # placeholder: return empty pix for now
        pix = QPixmap(120,80)
        pix.fill(QColor("#222222"))
        return pix
    return None

# ----------------- Filter Engine -----------------
class FilterEngine:
    """Filter results by type, extension, size, date, tags."""
    def __init__(self):
        self.filters = {}

    def set_filter(self, key, value):
        self.filters[key] = value

    def apply(self, results):
        filtered = []
        for score, doc in results:
            ok = True
            for key, val in self.filters.items():
                if key == "type":
                    ext = Path(doc['path']).suffix.lower()
                    if val.lower() == "pdf" and ext != ".pdf":
                        ok = False
                    elif val.lower() == "image" and ext not in [".jpg",".jpeg",".png"]:
                        ok = False
                    elif val.lower() == "video" and ext not in [".mp4",".avi",".mov"]:
                        ok = False
                elif key == "extension":
                    if not Path(doc['path']).suffix.lower() == val.lower():
                        ok = False
                elif key == "min_size":
                    if Path(doc['path']).stat().st_size < val:
                        ok = False
                elif key == "max_size":
                    if Path(doc['path']).stat().st_size > val:
                        ok = False
            if ok:
                filtered.append((score, doc))
        return filtered

# ----------------- Recent Searches -----------------
class RecentSearches:
    def __init__(self, max_items=20):
        self.max_items = max_items
        self.items = []

    def add(self, query):
        if query in self.items:
            self.items.remove(query)
        self.items.insert(0, query)
        if len(self.items) > self.max_items:
            self.items.pop()

    def get_all(self):
        return self.items

# ----------------- Extend CenterTab for Preview -----------------
def add_result_with_preview(self, title, snippet, ftype="txt", path=None):
    card = ResultCard(title, snippet, ftype, parent=self)
    if path:
        thumb_pix = generate_thumbnail(path)
        if thumb_pix:
            thumb_label = QLabel()
            thumb_label.setPixmap(thumb_pix)
            # insert thumbnail at start of card layout
            card.layout().insertWidget(0, thumb_label)
    self.vbox.addWidget(card)
    animate_fade_in(card, duration=300)
    animate_slide_in_from_right(card, distance=80, duration=360)
    card.enterEvent = lambda ev, c=card: c.setStyleSheet("background: rgba(84,222,255,0.04); padding:6px; border-radius:12px;")
    card.leaveEvent = lambda ev, c=card: c.setStyleSheet("padding:6px;")
CenterTab.add_result_with_preview = add_result_with_preview

# ----------------- Hook filters & recent searches into GUI -----------------
def init_filters_and_recent_searches(self):
    if not hasattr(self, "filters"):
        self.filters = FilterEngine()
    if not hasattr(self, "recent_searches"):
        self.recent_searches = RecentSearches()

ProMainWindow.init_filters_and_recent_searches = init_filters_and_recent_searches

# ----------------- Update AI search async to use preview & filters -----------------
def process_query_async_with_filters(self, query):
    tab = self.tabs.currentWidget()
    if not isinstance(tab, CenterTab):
        return
    tab.add_result("AI", "Processing your request… 🔄", "txt")

    def worker():
        se = self.core.search_engine
        results = se.search(query)
        # apply filters
        if hasattr(self, "filters"):
            results = self.filters.apply(results)
        time.sleep(0.5)
        # remove placeholder
        tab.vbox.itemAt(tab.vbox.count() - 1).widget().deleteLater()
        # add results with snippet + thumbnail
        for score, doc in results:
            snippet = generate_snippet(doc['content'], query)
            tab.add_result_with_preview(Path(doc['path']).name, snippet, Path(doc['path']).suffix[1:], doc['path'])
            # auto-tagging
            self.auto_tag_file(doc['path'])
        # status tip
        self.status.show_tip(f"{len(results)} result(s) found for '{query}'")
        # recent searches
        if hasattr(self, "recent_searches"):
            self.recent_searches.add(query)

    threading.Thread(target=worker, daemon=True).start()

ProMainWindow.process_query_async = process_query_async_with_filters

# ----------------- Global mini search bar placeholder -----------------
class MiniSearchBar(QLineEdit):
    """Floating global search bar, like Spotlight."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setPlaceholderText("Search your PC files (Ctrl+Shift+F)")
        self.setFixedWidth(400)
        self.setStyleSheet("border:2px solid #00ffcc; border-radius:10px; padding:6px; background:#121212; color:#fff;")
        self.returnPressed.connect(self.on_enter)

    def on_enter(self):
        text = self.text().strip()
        if text and self.parent():
            self.parent().process_query_async(text)
            self.clear()

ProMainWindow.mini_search_bar = MiniSearchBar

# ------------------- Part 9 of 10 -------------------
# File operations, tagging, favorites, smart folders



# ----------------- Tagging System -----------------
class TagManager:
    """Handles manual and AI-generated tags for files."""
    def __init__(self):
        self.file_tags = {}  # path -> set(tags)

    def add_tag(self, path, tag):
        if path not in self.file_tags:
            self.file_tags[path] = set()
        self.file_tags[path].add(tag)

    def remove_tag(self, path, tag):
        if path in self.file_tags and tag in self.file_tags[path]:
            self.file_tags[path].remove(tag)

    def get_tags(self, path):
        return list(self.file_tags.get(path, []))

    def auto_tag(self, path):
        """Generate basic AI tags based on file name/content."""
        tags = set()
        name = Path(path).stem.lower()
        if "lecture" in name or "class" in name:
            tags.add("lecture")
        if any(ext in path.lower() for ext in [".jpg",".png",".gif"]):
            tags.add("image")
        if any(ext in path.lower() for ext in [".mp4",".avi",".mov"]):
            tags.add("video")
        self.file_tags[path] = self.file_tags.get(path, set()).union(tags)

# ----------------- Favorites / Pin -----------------
class Favorites:
    def __init__(self):
        self.items = set()

    def add(self, path):
        self.items.add(path)

    def remove(self, path):
        self.items.discard(path)

    def is_fav(self, path):
        return path in self.items

# ----------------- Smart Folders / Saved Queries -----------------
class SmartFolder:
    """Virtual folder defined by query or tag filter."""
    def __init__(self, name, filter_fn):
        self.name = name
        self.filter_fn = filter_fn
        self.files = []

    def update(self, all_files):
        self.files = [f for f in all_files if self.filter_fn(f)]

class SmartFolderManager:
    def __init__(self):
        self.folders = {}

    def create(self, name, filter_fn):
        self.folders[name] = SmartFolder(name, filter_fn)

    def remove(self, name):
        if name in self.folders:
            del self.folders[name]

    def update_all(self, all_files):
        for sf in self.folders.values():
            sf.update(all_files)

# ----------------- File Operations -----------------
def open_file(path):
    import subprocess, platform
    if platform.system() == "Windows":
        os.startfile(path)
    elif platform.system() == "Darwin":
        subprocess.run(["open", path])
    else:
        subprocess.run(["xdg-open", path])

def open_containing_folder(path):
    import subprocess, platform
    folder = str(Path(path).parent)
    if platform.system() == "Windows":
        subprocess.run(["explorer", folder])
    elif platform.system() == "Darwin":
        subprocess.run(["open", folder])
    else:
        subprocess.run(["xdg-open", folder])

def copy_file(src, dest_folder):
    Path(dest_folder).mkdir(parents=True, exist_ok=True)
    return copy2(src, dest_folder)

def move_file(src, dest_folder):
    Path(dest_folder).mkdir(parents=True, exist_ok=True)
    return move(src, dest_folder)

def delete_file(path):
    try:
        Path(path).unlink()
    except Exception as e:
        print("Delete failed:", e)

# ----------------- Extend CenterTab for File Actions -----------------
def add_result_with_actions(self, title, snippet, ftype="txt", path=None):
    card = ResultCard(title, snippet, ftype, parent=self)
    if path:
        thumb_pix = generate_thumbnail(path)
        if thumb_pix:
            thumb_label = QLabel()
            thumb_label.setPixmap(thumb_pix)
            card.layout().insertWidget(0, thumb_label)
        # Right-click context menu for file actions
        def context_event(ev):
            menu = QMenu()
            open_act = menu.addAction("Open File")
            open_folder_act = menu.addAction("Open Folder")
            copy_act = menu.addAction("Copy To...")
            move_act = menu.addAction("Move To...")
            delete_act = menu.addAction("Delete")
            fav_act = menu.addAction("Toggle Favorite")
            action = menu.exec(card.mapToGlobal(ev.pos()))
            if action == open_act:
                open_file(path)
            elif action == open_folder_act:
                open_containing_folder(path)
            elif action == copy_act:
                dest, _ = QFileDialog.getExistingDirectory(None, "Select folder to copy")
                if dest:
                    copy_file(path, dest)
            elif action == move_act:
                dest, _ = QFileDialog.getExistingDirectory(None, "Select folder to move")
                if dest:
                    move_file(path, dest)
            elif action == delete_act:
                delete_file(path)
            elif action == fav_act:
                if hasattr(self, "favorites"):
                    if self.favorites.is_fav(path):
                        self.favorites.remove(path)
                    else:
                        self.favorites.add(path)
        card.setContextMenuPolicy(Qt.CustomContextMenu)
        card.customContextMenuRequested.connect(context_event)
    self.vbox.addWidget(card)
    animate_fade_in(card, duration=300)
    animate_slide_in_from_right(card, distance=80, duration=360)
CenterTab.add_result_with_actions = add_result_with_actions

# ----------------- Hook tagging and favorites into GUI -----------------
def init_tags_and_favorites(self):
    if not hasattr(self, "tag_manager"):
        self.tag_manager = TagManager()
    if not hasattr(self, "favorites"):
        self.favorites = Favorites()
    if not hasattr(self, "smart_folder_mgr"):
        self.smart_folder_mgr = SmartFolderManager()

ProMainWindow.init_tags_and_favorites = init_tags_and_favorites

# ----------------- Example: auto-tagging hook -----------------
def auto_tag_file(self, path):
    if hasattr(self, "tag_manager"):
        self.tag_manager.auto_tag(path)
ProMainWindow.auto_tag_file = auto_tag_file

# ----------------- Override send to include file actions & tagging -----------------
def on_send_clicked_with_actions(self):
    text = self.input.toPlainText().strip()
    if not text:
        return
    if not self._first_input_done:
        self._first_input_done = True
        try:
            animate_fade_out(self.welcome, duration=360)
        except Exception:
            pass
        self.welcome.hide()
        self.tabs.show()
        self.add_tab("Search")
        self.status.show_tip("First query detected — UI ready")
    self.history_list.addItem(text)
    self.input.clear()
    # search async
    self.process_query_async(text)

ProMainWindow.on_send_clicked = on_send_clicked_with_actions

# ------------------- Part 10 of 10 -------------------
# AI-powered search, multimedia, OCR, transcription, summaries, export, background indexing

import os
import time
import threading
import mimetypes

# ----------------- AI Query & Feedback -----------------
class AIQueryProcessor:
    """Simulates AI response for user queries and file processing."""
    def __init__(self, gui_window):
        self.gui = gui_window

    def process_query(self, query, callback=None):
        """Simulate AI processing: immediate response + file search in background."""
        self.gui.status.show_tip("Processing query with AI…")
        threading.Thread(target=self._background_search, args=(query, callback), daemon=True).start()

    def _background_search(self, query, callback):
        time.sleep(0.8)  # simulate processing delay
        # Fake search results for demonstration
        fake_files = [
            {"title": f"{query} - Notes.pdf", "snippet": "Found in Lecture 2", "path": f"C:/Files/{query}_notes.pdf"},
            {"title": f"{query} - Image.png", "snippet": "Screenshot from project", "path": f"C:/Files/{query}.png"},
            {"title": f"{query} - Video.mp4", "snippet": "Lecture segment", "path": f"C:/Files/{query}.mp4"},
        ]
        for f in fake_files:
            if hasattr(self.gui, "auto_tag_file"):
                self.gui.auto_tag_file(f["path"])
            cur_tab = self.gui.tabs.currentWidget()
            if cur_tab.__class__.__name__ == "CenterTab":
                cur_tab.add_result_with_actions(f["title"], f["snippet"], mimetypes.guess_type(f["path"])[0] or "txt", f["path"])
        self.gui.status.show_tip(f"Query processed: {query}")
        if callback:
            callback(fake_files)

# ----------------- OCR & Transcription -----------------
class OCRProcessor:
    def extract_text(self, path):
        if path.lower().endswith((".png",".jpg",".jpeg",".tiff")):
            return "Extracted text from image (OCR)"
        elif path.lower().endswith(".pdf"):
            return "Extracted text from PDF"
        return ""

class AudioTranscriber:
    def transcribe(self, path):
        if path.lower().endswith((".mp3",".wav",".m4a")):
            return "Transcribed audio content"
        return ""

# ----------------- Video Scene Finder -----------------
class VideoSceneFinder:
    def find_scene(self, path, description):
        if path.lower().endswith((".mp4",".avi",".mov")):
            return [f"{path} - timestamp 00:01:23 matches '{description}'"]
        return []

# ----------------- Smart Summaries -----------------
class Summarizer:
    def summarize_text(self, text, max_sentences=5):
        lines = text.split("\n")
        return "\n".join(lines[:max_sentences]) + ("..." if len(lines) > max_sentences else "")

# ----------------- Recommendations -----------------
class RecommendationEngine:
    def recommend_files(self, query, all_files):
        return [f for f in all_files if query.lower() in f.lower()]

# ----------------- Export -----------------
def export_results(results, filepath="results_export.csv"):
    import csv
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Title","Snippet","Path"])
        for r in results:
            writer.writerow([r.get("title",""), r.get("snippet",""), r.get("path","")])

# ----------------- Background Indexing -----------------
class BackgroundIndexer:
    def __init__(self, gui_window, paths_to_index=None):
        self.gui = gui_window
        self.paths = paths_to_index or [os.path.expanduser("~")]
        self.indexed_files = []
        self._stop_flag = False

    def start(self):
        threading.Thread(target=self.run_indexing, daemon=True).start()

    def run_indexing(self):
        for path in self.paths:
            if self._stop_flag:
                break
            for root, dirs, files in os.walk(path):
                for f in files:
                    full_path = os.path.join(root, f)
                    self.indexed_files.append(full_path)
                    if hasattr(self.gui, "auto_tag_file"):
                        self.gui.auto_tag_file(full_path)
                    time.sleep(0.002)
        if hasattr(self.gui, "status") and hasattr(self.gui.status, "show_tip"):
            self.gui.status.show_tip("Background indexing completed")

    def stop(self):
        self._stop_flag = True

# ----------------- Hook AI & Indexer into GUI -----------------
def init_ai_features(self):
    if not hasattr(self, "ai_processor"):
        self.ai_processor = AIQueryProcessor(self)
    if not hasattr(self, "ocr_processor"):
        self.ocr_processor = OCRProcessor()
    if not hasattr(self, "transcriber"):
        self.transcriber = AudioTranscriber()
    if not hasattr(self, "scene_finder"):
        self.scene_finder = VideoSceneFinder()
    if not hasattr(self, "summarizer"):
        self.summarizer = Summarizer()
    if not hasattr(self, "recommender"):
        self.recommender = RecommendationEngine()
    if not hasattr(self, "bg_indexer"):
        self.bg_indexer = BackgroundIndexer(self)
        self.bg_indexer.start()

# Override query processing
def process_query_async(self, query):
    if hasattr(self, "ai_processor"):
        self.ai_processor.process_query(query)

# Attach to ProMainWindow safely (no widget creation here)
ProMainWindow.init_ai_features = init_ai_features
ProMainWindow.process_query_async = process_query_async

# ----------------- Safe GUI subclass -----------------
class ProMainWindowSafe(ProMainWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_tags_and_favorites()  # UI setup only
        # DO NOT start threads here; init_ai_features() will start them AFTER QApplication

# ----------------- Main entry -----------------
if __name__ == "__main__":
    import sys
    from PySide6.QtWidgets import QApplication

    # Step 1: Create QApplication first
    app = QApplication(sys.argv)

    # Step 2: Create main window AFTER QApplication
    window = ProMainWindowSafe()

    # Step 3: Initialize AI/features AFTER window exists
    window.init_ai_features()  # starts BackgroundIndexer safely

    # Step 4: Show the window
    window.show()

    # Step 5: Start event loop
    sys.exit(app.exec())


