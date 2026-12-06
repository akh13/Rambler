"""Main window: library, job queue, player, drag-and-drop."""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path, PurePosixPath

from PySide6.QtCore import (QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt, QThread, QTimer, QUrl,
                            Signal)
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtGui import QAction, QBrush, QColor, QDesktopServices, QIcon
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QInputDialog, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy, QSplitter, QStyle, QTreeView,
                               QTabWidget, QToolBar, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__
from ..config import Config
from ..engines import Cancelled, EngineError, make_engine
from ..library import Recording, scan
from ..pipeline import expand_drops, import_files, run_post_hook, transcribe_one
from ..syncer import Plan, build_plan, execute, human
from ..search import SearchIndex
from ..transcript import Transcript, read_summary
from . import theme
from .player import PlayerPanel, fmt_time
from .settings import SettingsDialog, set_autostart
from .. import recorders as R
from .library_model import (C_COPIES, C_FOLDER, C_MOD, C_NAME, C_SIZE, C_SPK, C_STATUS, C_SUBS, C_SUMM, C_TAGS, COLS,
                            FilterProxy, LibraryModel, TagChips)
from .workers import JobContext, Worker
from ..tags import TagStore

class BgWorker(QThread):
    """Background task outside the main job queue (search indexing, Open WebUI pushes)."""
    progress = Signal(int, int)
    log = Signal(str)
    result = Signal(object)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn
        import threading
        self.cancel = threading.Event()

    def run(self):
        try:
            self.result.emit(self.fn(self))
        except Exception as e:          # surfaced in the log, never fatal
            self.log.emit(f"{type(e).__name__}: {e}")
            self.result.emit(None)


class DropOverlay(QLabel):
    def __init__(self, parent):
        super().__init__("Drop recordings to add them to your library", parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: rgba(30,90,160,0.82); color: white; font-size: 22px; "
                           "border: 3px dashed white; border-radius: 12px;")
        self.hide()


class MainWindow(QMainWindow):
    def __init__(self, open_files: list[Path] | None = None):
        super().__init__()
        self.open_files = open_files or []
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(QIcon.fromTheme("audio-input-microphone"))
        self.resize(1320, 820)
        self.setAcceptDrops(True)
        self.cfg = Config.load()
        self.worker: Worker | None = None
        self.queue_after: list = []          # follow-up steps to run when the current job ends
        self._last_avail: tuple = ()

        # ---- toolbar
        st = self.style()
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        self.act_scan = QAction(st.standardIcon(QStyle.SP_BrowserReload), "Rescan", self)
        self.act_trans = QAction(st.standardIcon(QStyle.SP_MediaPlay), "Transcribe new", self)
        self.act_trans_sel = QAction("Transcribe selected", self)
        self.act_sync = QAction(st.standardIcon(QStyle.SP_DriveHDIcon), "Sync", self)
        self.act_add = QAction(st.standardIcon(QStyle.SP_FileDialogNewFolder), "Add files…", self)
        self.act_settings = QAction(st.standardIcon(QStyle.SP_FileDialogDetailedView), "Settings", self)
        self.act_setup = QAction(st.standardIcon(QStyle.SP_MessageBoxWarning), "Set up engine…", self)
        self.act_setup.setToolTip("Build whisper.cpp for your GPU and download models")
        self.act_import = QAction(st.standardIcon(QStyle.SP_DriveCDIcon), "Import from recorder", self)
        self.act_import.setVisible(False)
        self.act_trans.setToolTip("Transcribe every recording that has no transcript yet")
        self.act_sync.setToolTip("Make every connected folder hold the same recordings and transcripts")
        self.chk_srt = QCheckBox("Make SRT subtitles")
        self.chk_srt.setChecked(self.cfg.generate_srt)
        for a in (self.act_scan, self.act_add, self.act_import):
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self.act_trans)
        tb.addAction(self.act_trans_sel)
        tb.addWidget(self.chk_srt)
        tb.addSeparator()
        tb.addAction(self.act_sync)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.engine_label = QLabel()
        self.engine_label.setContentsMargins(0, 0, 10, 0)
        tb.addWidget(self.engine_label)
        tb.addAction(self.act_setup)
        self.act_theme = QAction("", self)
        self.act_theme.triggered.connect(self._toggle_theme)
        tb.addAction(self.act_theme)
        tb.addAction(self.act_settings)

        # ---- drive chips
        self.drive_bar = QHBoxLayout()
        self.drive_bar.setContentsMargins(8, 4, 8, 0)
        drive_w = QWidget()
        drive_w.setLayout(self.drive_bar)

        # ---- library
        self.model = LibraryModel(self)
        self.proxy = FilterProxy(self)
        self.proxy.setSourceModel(self.model)
        self.model.grouped = self.cfg.group_takes
        self.table = QTreeView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(C_MOD, Qt.DescendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setUniformRowHeights(True)
        self.table.setWordWrap(False)
        self.table.setRootIsDecorated(self.cfg.group_takes)
        self.table.setExpandsOnDoubleClick(False)       # double-click plays; the arrow expands
        self.table.setItemDelegateForColumn(C_TAGS, TagChips(self.model, self.table))
        hh = self.table.header()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setSectionResizeMode(C_SUMM, QHeaderView.Stretch)
        hh.setStretchLastSection(True)
        for col, w in ((C_STATUS, 195), (C_NAME, 200), (C_TAGS, 110), (C_FOLDER, 60), (C_SIZE, 75), (C_MOD, 125),
                       (C_COPIES, 55), (C_SUBS, 65), (C_SPK, 100)):
            self.table.setColumnWidth(col, w)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)
        self.table.selectionModel().currentRowChanged.connect(self._on_current)
        self.table.doubleClicked.connect(lambda i: self._on_current(i, None, autoplay=True))

        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter by name, folder, tag, speaker or summary…")
        self.search.setClearButtonEnabled(True)
        self.show_mode = QComboBox()
        for label, mode in (("All recordings", "all"), ("To be transcribed", "pending"),
                            ("Missing subtitles", "nosrt"), ("Not on every drive", "missing")):
            self.show_mode.addItem(label, mode)
        self.tag_filter = QComboBox()
        self.tag_filter.setMinimumWidth(120)
        self.tag_filter.setToolTip("Show only recordings with this tag")
        self.btn_tags = QPushButton("Tags…")
        self.btn_tags.setToolTip("Create, rename, recolour or delete tags")
        self.btn_tags.clicked.connect(self.manage_tags)
        self.chk_group = QCheckBox("Group takes")
        self.chk_group.setToolTip("Nest multitrack tracks and backups under the take's mix")
        self.chk_group.setChecked(self.cfg.group_takes)
        self.chk_group.toggled.connect(self._set_grouped)
        self.search.textChanged.connect(self._apply_filter)
        self.show_mode.currentIndexChanged.connect(self._apply_filter)
        self.tag_filter.currentIndexChanged.connect(self._apply_filter)
        self.counts = QLabel()

        lib = QWidget()
        ll = QVBoxLayout(lib)
        ll.setContentsMargins(8, 4, 4, 4)
        fr = QHBoxLayout()
        fr.addWidget(self.search, 1)
        fr.addWidget(self.show_mode)
        fr.addWidget(self.tag_filter)
        fr.addWidget(self.btn_tags)
        fr.addWidget(self.chk_group)
        ll.addLayout(fr)
        ll.addWidget(self.table, 1)
        ll.addWidget(self.counts)

        self.index = SearchIndex()
        self._index_job = None
        self.left_tabs = QTabWidget()
        self.left_tabs.setDocumentMode(True)
        self.left_tabs.addTab(lib, "Library")
        self.left_tabs.addTab(self._build_search_tab(), "Search transcripts")

        self.player = PlayerPanel()
        self.player.message.connect(self.log)
        self.player.edited.connect(self._on_transcript_edited)
        self.player.speaker_source = self.index.all_speakers
        self.player.show_confidence = self.cfg.show_confidence
        self.player.live = self.cfg.live_visualizer
        self.player.screen.show_wave = self.cfg.show_waveform
        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.setContentsMargins(4, 4, 8, 4)
        pl.addWidget(self.player)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.left_tabs)
        split.addWidget(pw)
        split.setSizes([760, 560])

        # ---- job area
        self.job_title = QLabel("Idle")
        self.job_title.setStyleSheet("font-weight: 600;")
        self.job_detail = QLabel("")
        self.bar_item = QProgressBar()
        self.bar_item.setFormat("%p%")
        self.bar_all = QProgressBar()
        self.bar_all.setFormat("%v / %m")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_log = QPushButton("Log")
        self.btn_log.setCheckable(True)
        self.logview = QPlainTextEdit()
        self.logview.setReadOnly(True)
        self.logview.setMaximumBlockCount(5000)
        self.logview.setMaximumHeight(160)
        self.logview.hide()
        self.btn_log.toggled.connect(self.logview.setVisible)
        job = QWidget()
        jl = QVBoxLayout(job)
        jl.setContentsMargins(8, 2, 8, 6)
        r1 = QHBoxLayout()
        r1.addWidget(self.job_title)
        r1.addWidget(self.job_detail, 1)
        r1.addWidget(self.btn_log)
        r1.addWidget(self.btn_cancel)
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Current"))
        r2.addWidget(self.bar_item, 2)
        r2.addWidget(QLabel("Overall"))
        r2.addWidget(self.bar_all, 1)
        jl.addLayout(r1)
        jl.addLayout(r2)
        jl.addWidget(self.logview)

        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(drive_w)
        cl.addWidget(split, 1)
        cl.addWidget(job)
        self.setCentralWidget(central)
        self.overlay = DropOverlay(central)

        self.player.install_shortcuts(self)
        self.act_scan.triggered.connect(lambda: self.start_scan())
        self.act_trans.triggered.connect(lambda: self.transcribe([r for r in self.model.recs if r.pending]))
        self.act_trans_sel.triggered.connect(lambda: self.transcribe(self.selected(), force=True))
        self.act_sync.triggered.connect(self.sync_clicked)
        self.act_add.triggered.connect(self._add_files)
        self.act_settings.triggered.connect(self.open_settings)
        self.act_setup.triggered.connect(self.open_engine_setup)
        self.act_import.triggered.connect(lambda: [self.import_from_recorder(r, m) for r, m in self._recorders_now[:1]])
        self._recorders_now: list = []
        self._rec_state: dict[str, tuple[str, str]] = {}   # name -> (state, detail)
        self._rec_unplugged: set[str] = set()
        self._handled_recorders: set[str] = set()
        self.chk_srt.toggled.connect(self._srt_toggled)

        self._bg: set = set()
        self.tags = TagStore()
        self._player_rec = None
        try:
            from PySide6.QtGui import QGuiApplication
            QGuiApplication.styleHints().colorSchemeChanged.connect(self._system_scheme_changed)
        except (AttributeError, RuntimeError):
            pass
        self.apply_theme()

        self.drive_timer = QTimer(self)
        self.drive_timer.timeout.connect(self._poll_drives)
        self.drive_timer.start(4000)
        self._refresh_drive_bar()
        self._refresh_engine()
        QTimer.singleShot(0, self._startup)

    # ================================================================ startup / settings
    def _startup(self):
        if not self.cfg.audio_dirs or not self.cfg.transcript_dirs:
            self.open_settings(first_run=True)
        if not make_engine(self.cfg).available()[0] and not self.cfg.engine_setup_declined:
            self.open_engine_setup()
            if not make_engine(self.cfg).available()[0]:
                self.cfg.engine_setup_declined = True     # don't nag every launch; toolbar button stays
                self.cfg.save()
        if self.open_files:
            files, self.open_files = self.open_files, []
            self.start_scan(then=lambda _: self.add_paths(files))
        elif self.cfg.auto_on_launch:
            self.run_auto("Opened Rambler")
        else:
            self.start_scan()

    def open_settings(self, first_run=False):
        if self.busy():
            QMessageBox.information(self, APP_NAME, "Settings can be changed once the current job finishes.")
            return
        dlg = SettingsDialog(self.cfg, self, first_run=first_run)
        if dlg.exec() == QDialog.Accepted:
            self.cfg = dlg.collect()
            self.player.show_confidence = self.cfg.show_confidence
            self.player.live = self.cfg.live_visualizer
            self.player.screen.show_wave = self.cfg.show_waveform
            self.apply_theme()
            if getattr(dlg, "send_all_owui", False):
                self.push_owui([r for r in self.model.recs if r.txt], force_log=True)
            self.cfg.save()
            try:
                set_autostart(self.cfg.start_minimized)
            except OSError as e:
                self.log(f"Could not update autostart: {e}")
            self.chk_srt.setChecked(self.cfg.generate_srt)
            self._refresh_drive_bar()
            self._refresh_engine()
            if not first_run:
                self.start_scan()

    def _srt_toggled(self, on):
        self.cfg.generate_srt = on
        self.cfg.save()

    def _refresh_engine(self):
        ok, msg = make_engine(self.cfg).available()
        self.engine_label.setText(("● " if ok else "⚠ ") + msg)
        self.engine_label.setStyleSheet(f"color: {theme.c('done') if ok else theme.c('failed')};")
        self.engine_label.setToolTip(msg)
        self.act_setup.setVisible(not ok)
        return ok

    def open_engine_setup(self):
        if self.busy():
            return
        from .engine_setup import EngineSetupDialog
        dlg = EngineSetupDialog(self.cfg, self)
        if dlg.exec() == QDialog.Accepted and dlg.result_cfg:
            self.cfg = dlg.result_cfg
            self.cfg.save()
        self._refresh_engine()

    # ================================================================ drives
    def _availability(self):
        return tuple(Config.expand(d).is_dir() for d in self.cfg.audio_dirs + self.cfg.transcript_dirs)

    def _refresh_drive_bar(self):
        while self.drive_bar.count():
            w = self.drive_bar.takeAt(0).widget()
            if w:
                w.deleteLater()
        self._last_avail = self._availability()
        for kind, dirs in (("🎙", self.cfg.audio_dirs), ("📝", self.cfg.transcript_dirs)):
            for i, d in enumerate(dirs):
                ok = Config.expand(d).is_dir()
                parts = Config.expand(d).parts
                if len(parts) > 3 and parts[1] in ("media", "run") and "media" in parts[:3]:
                    i_lbl = parts.index("media") + 2            # /media/<user>/<LABEL>/...
                    name = "/".join(parts[i_lbl:i_lbl + 1] + parts[-1:]) if len(parts) > i_lbl + 1 else parts[-1]
                else:
                    name = "/".join(parts[-2:])
                lab = QLabel(f"{kind} {name}{' ★' if i == 0 else ''}")
                lab.setToolTip(f"{d}\n{'Connected' if ok else 'Not connected'}{' · primary' if i == 0 else ''}")
                lab.setStyleSheet(
                    "padding: 2px 8px; border-radius: 9px; " +
                    (f"background: {theme.c('chip_ok_bg')}; color: {theme.c('chip_ok_fg')};" if ok else
                     f"background: {theme.c('chip_off_bg')}; color: {theme.c('chip_off_fg')}; "
                     "text-decoration: line-through;"))
                self.drive_bar.addWidget(lab)
        ok_, off, busy, err = (f"background: {theme.c(k + '_bg')}; color: {theme.c(k + '_fg')};"
                               for k in ("chip_ok", "chip_off", "chip_busy", "chip_err"))
        styles = {
            "absent": ("", off),
            "connected": (" · connected", ok_ + " font-weight: 600;"),
            "importing": (" · working…", busy + " font-weight: 600;"),
            "done": (" · ✓ safe to switch back", ok_),
            "error": (" · problem, see Log", err),
            "waiting": (" · waiting for your drives", busy),
        }
        for rec in R.recorders(self.cfg):
            if not rec.enabled:
                continue
            state, detail = self._rec_state.get(rec.name, ("absent", ""))
            suffix, style = styles[state]
            lab = QLabel(f"📼 {rec.name}{suffix}")
            tips = {"absent": f"Not connected. Plug it in and switch it to card reader mode "
                              f"(looking for a card labelled '{rec.label}').",
                    "connected": "Card detected.", "importing": "Importing, transcribing and syncing.",
                    "done": "Finished and unmounted.", "error": "Something went wrong.",
                    "waiting": "Plug in or open a drive with your recording folder; the import starts by itself."}
            lab.setToolTip(tips[state] + (f"\n{detail}" if detail else ""))
            lab.setStyleSheet("padding: 2px 8px; border-radius: 9px; " + style)
            self.drive_bar.addWidget(lab)
        self.drive_bar.addStretch(1)

    def _poll_drives(self):
        self._poll_recorders()
        if not self.busy():
            self._fresh_tags()
        now = self._availability()
        if now == self._last_avail:
            return
        appeared = any(n and not o for n, o in zip(now, self._last_avail)) if len(now) == len(self._last_avail) else True
        if appeared:
            # a card whose import failed (no drive to import into, drive full...) gets another go
            for rec in R.recorders(self.cfg):
                if self._rec_state.get(rec.name, ("",))[0] == "error":
                    self._handled_recorders = {k for k in self._handled_recorders
                                               if not k.startswith(rec.name + "|")}
                    self._set_rec_state(rec.name, "connected")
        self._refresh_drive_bar()
        if self.busy():
            return
        if appeared and self.cfg.auto_on_drive_connect:
            self.run_auto("Drive connected")
        else:
            self.start_scan()

    # ================================================================ recorders
    def _set_rec_state(self, name: str, state: str, detail: str = ""):
        if self._rec_state.get(name) != (state, detail):
            self._rec_state[name] = (state, detail)
            self._refresh_drive_bar()

    def _poll_recorders(self):
        if not self.busy():
            R.automount(self.cfg, self.log)   # desktops like COSMIC only mount when you open the drive
        conns = R.connected(self.cfg)
        self._recorders_now = conns
        if not self.busy():
            self._offer_new_cards()
        seen = {r.name: m for r, m in conns}
        for rec in R.recorders(self.cfg):
            state = self._rec_state.get(rec.name, ("absent", ""))[0]
            m = seen.get(rec.name)
            if m is None:
                if state in ("connected", "error", "waiting"):
                    self._set_rec_state(rec.name, "absent")
                elif state == "done":
                    self._rec_unplugged.add(rec.name)    # keep the "safe to switch back" chip until next time
            elif state == "absent" or (state in ("done", "error") and rec.name in self._rec_unplugged):
                self._rec_unplugged.discard(rec.name)
                self.log(f"{rec.name} detected at {m.target} (label {m.label or '?'}, {m.fstype or '?'}, "
                         f"{m.source or '?'})")
                self._set_rec_state(rec.name, "connected", str(m.target))
        present = {f"{r.name}|{m.source}|{m.target}" for r, m in conns}
        self._handled_recorders &= present
        if conns:
            r, m = conns[0]
            self.act_import.setText(f"Import from {r.name}")
            self.act_import.setToolTip(f"{m.target} ({m.label or 'no label'})")
        self.act_import.setVisible(bool(conns))
        for r, m in conns:
            key = f"{r.name}|{m.source}|{m.target}"
            if key in self._handled_recorders or not r.auto_import:
                continue
            if not self.cfg.audio_roots():
                # the card beat the library drives; hold it until one of them shows up
                if self._rec_state.get(r.name, ("",))[0] != "waiting":
                    self.log(f"{r.name} connected at {m.target}; waiting for a recording folder to be connected "
                             "before importing.")
                    self._set_rec_state(r.name, "waiting", str(m.target))
                continue
            if self.busy():
                return          # try again on the next poll
            self._handled_recorders.add(key)
            self.log(f"{r.name} connected at {m.target}")
            self.import_from_recorder(r, m)
            return

    def _offer_new_cards(self):
        """A recorder card we don't know yet (Zoom, Sony, another TASCAM...): ask once per insertion."""
        mounts = R.list_mounts()
        present = {f"{m.source}|{m.target}" for m in mounts}
        self._offered = getattr(self, "_offered", set()) & present
        fresh = [m for m in mounts if f"{m.source}|{m.target}" not in self._offered]
        if not fresh:
            return
        for m in fresh:
            self._offered.add(f"{m.source}|{m.target}")
        for m, prof in R.unclaimed(self.cfg, fresh):
            label = m.label or m.target.name
            self.log(f"{label}: looks like a {prof.name} card ({m.target})")
            if self.isMinimized():
                self._notify(APP_NAME, f"{prof.name} card connected ({label}). Open Rambler to import it.")
            box = QMessageBox(self)
            box.setWindowTitle(APP_NAME)
            box.setIcon(QMessageBox.Question)
            box.setText(f"A {prof.name} card is connected ({label}).")
            box.setInformativeText("Import its recordings into your library, transcribe them and sync? "
                                   "Nothing on the card is changed.")
            b_yes = box.addButton("Import, and do this automatically next time", QMessageBox.AcceptRole)
            box.addButton("Not now", QMessageBox.RejectRole)
            b_never = box.addButton("Never for this card", QMessageBox.DestructiveRole)
            box.setDefaultButton(b_yes)
            box.exec()
            if box.clickedButton() is b_never:
                self.cfg.ignored_cards.append(m.uuid or label)
                self.cfg.save()
            elif box.clickedButton() is b_yes:
                rec = R.recorder_for_card(m, prof)
                self.cfg.recorders.append(rec.to_dict())
                self.cfg.save()
                self.log(f"Added recorder {rec.name} (reads {rec.card_subdir or 'the whole card'}).")
                self._refresh_drive_bar()
                self.import_from_recorder(rec, m)
                return

    def import_from_recorder(self, rec: "R.Recorder", mount: "R.Mount"):
        if self.busy():
            return
        with R.pipeline_lock() as got:
            if not got:
                self.log("`rambler watch` is already handling this; skipping.")
                return
        cfg = self.cfg
        self._handled_recorders.add(f"{rec.name}|{mount.source}|{mount.target}")
        self._set_rec_state(rec.name, "importing", str(mount.target))
        if self.isMinimized():
            self._notify(APP_NAME, f"{rec.name} connected, importing new recordings…")

        def job(ctx: JobContext):
            return R.import_recorder(cfg, rec, mount, ctx.log,
                                     lambda d, t, s: (ctx.progress(d / t if t else 1, s),
                                                      ctx.overall(int(d / 1_048_576), max(1, int(t / 1_048_576)), s)),
                                     ctx.cancel)

        def finish_card(n_imported):
            def unmount_job(ctx: JobContext):
                ctx.progress(0, "Flushing and unmounting card")
                return R.unmount(mount, ctx.log)

            def unmounted(ok):
                self._set_rec_state(rec.name, "done" if ok else "connected",
                                    f"{n_imported} new recording(s) this time")
                self._notify(APP_NAME, f"{rec.name}: {n_imported} new recording(s) imported, transcribed and synced."
                             + (" Card unmounted, safe to switch the recorder back." if ok else ""))
            if rec.unmount_after:
                self.run_job(f"Unmounting {rec.name}", unmount_job, unmounted)
            else:
                unmounted(False)

        def imported(rels):
            self.log(f"{rec.name}: {len(rels)} new recording(s)")

            def after_scan(recs):
                if rels:
                    self._reselect(rels[0])
                pending = [r for r in recs if r.pending]
                after = lambda: self.start_sync(confirm=False, then=lambda: finish_card(len(rels)))
                if pending and make_engine(self.cfg).available()[0]:
                    self.transcribe(pending, want_srt=self.cfg.generate_srt, then=after)
                else:
                    after()
            self.start_scan(then=after_scan)
        self.run_job(f"Importing from {rec.name}", job, imported,
                     on_fail=lambda e: (self._set_rec_state(rec.name, "error", e),
                                        QMessageBox.warning(self, APP_NAME, f"Import from {rec.name} failed:\n{e}")))

    # ================================================================ job plumbing
    def busy(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def log(self, text: str):
        self.logview.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {text}")

    def _set_actions(self, enabled: bool):
        for a in (self.act_scan, self.act_trans, self.act_trans_sel, self.act_sync, self.act_add, self.act_settings,
                  self.act_setup, self.act_import):
            a.setEnabled(enabled)
        self.btn_cancel.setEnabled(not enabled)

    def run_job(self, title: str, fn, on_done=None, on_fail=None):
        w = Worker(title, fn, self)
        self.worker = w
        self.job_title.setText(title)
        self.job_detail.setText("")
        self.bar_item.setValue(0)
        self.bar_all.setRange(0, 1)
        self.bar_all.setValue(0)
        self._set_actions(False)
        w.progress.connect(lambda f, t: (self.bar_item.setRange(0, 1000), self.bar_item.setValue(int(f * 1000)),
                                         self.job_detail.setText(t)))
        w.overall.connect(lambda d, t, s: (self.bar_all.setRange(0, max(1, t)), self.bar_all.setValue(d),
                                           self.job_detail.setText(s) if s else None))
        w.log.connect(self.log)
        w.item_state.connect(self.model.set_overlay)

        def finish(ok, payload):
            self.worker = None
            w.deleteLater()
            self._set_actions(True)
            self.job_title.setText("Idle")
            self.job_detail.setText("")
            if ok:
                if on_done:
                    on_done(payload)
            else:
                self.log(f"{title} failed: {payload}")
                if on_fail:
                    on_fail(payload)
                else:
                    QMessageBox.warning(self, APP_NAME, f"{title} failed:\n{payload}")
                self.queue_after.clear()
            if not self.busy() and self.queue_after:
                nxt = self.queue_after.pop(0)
                nxt()
        w.succeeded.connect(lambda p: finish(True, p))
        w.failed.connect(lambda e: finish(False, e))
        self.log(title)
        w.start()

    def _cancel(self):
        if self.worker:
            self.worker.cancel()
            self.queue_after.clear()
            self.job_detail.setText("Cancelling…")

    def selected(self) -> list[Recording]:
        out = []
        for i in self.table.selectionModel().selectedRows(0):
            r = self.model.rec_at(self.proxy.mapToSource(i))
            if r is not None and r not in out:
                out.append(r)
        return out

    def _select_rel(self, rel) -> bool:
        """Make this recording the current row (expanding its take), without reloading the player."""
        src = self.model.index_of(rel)
        idx = self.proxy.mapFromSource(src)
        if not idx.isValid():
            return False
        if idx.parent().isValid():
            self.table.expand(idx.parent())
        self.table.selectionModel().blockSignals(True)
        self.table.setCurrentIndex(idx)
        self.table.selectionModel().blockSignals(False)
        self.table.scrollTo(idx)
        return True

    # ================================================================ scan
    def start_scan(self, then=None):
        cfg = self.cfg

        def job(ctx: JobContext):
            ctx.progress(0, "Reading folders")
            return scan(cfg)

        def done(recs):
            cur = self._current_rec()
            self.model.set_recs(recs, len(self.cfg.audio_roots()))
            self.model.set_info(self.index.doc_info())
            self._load_tags()
            QTimer.singleShot(0, self.start_indexing)
            self._update_counts()
            if cur:
                self._reselect(cur.rel)
            if then:
                then(recs)
        self.run_job("Scanning", job, done)

    def _update_counts(self):
        recs = self.model.recs
        pending = sum(1 for r in recs if r.pending)
        nosrt = sum(1 for r in recs if r.transcribed and not r.srt)
        missing = sum(1 for r in recs if len(r.locations) < len(self.cfg.audio_roots()))
        self.counts.setText(f"{len(recs)} recordings · {pending} to be transcribed · {nosrt} without subtitles"
                            f" · {missing} not on every connected drive")
        self.act_trans.setText(f"Transcribe new ({pending})" if pending else "Transcribe new")

    def _apply_filter(self):
        self.proxy.set_filter(self.search.text(), self.show_mode.currentData(), self.tag_filter.currentData() or "")
        if self.model.grouped and (self.search.text() or self.tag_filter.currentData()
                                   or self.show_mode.currentData() != "all"):
            self.table.expandAll()                   # show which track matched

    def _set_grouped(self, on: bool):
        cur = self._current_rec()
        self.cfg.group_takes = on
        self.cfg.save()
        self.model.set_grouped(on)
        self.table.setRootIsDecorated(on)
        if cur:
            self._select_rel(cur.rel)

    # ================================================================ transcription
    def transcribe(self, recs: list[Recording], want_srt: bool | None = None, force=False, then=None):
        if not recs:
            if not then:
                self.statusBar().showMessage("Nothing to transcribe.", 5000)
            else:
                then()
            return
        if not self._refresh_engine():
            QMessageBox.warning(self, APP_NAME, make_engine(self.cfg).available()[1])
            return
        if not self.cfg.transcript_roots():
            QMessageBox.warning(self, APP_NAME, "None of the transcript folders are connected.")
            return
        if force and any(r.transcribed for r in recs):
            if QMessageBox.question(self, APP_NAME, "Some selected recordings already have transcripts. "
                                    "Transcribe them again and replace them?") != QMessageBox.Yes:
                recs = [r for r in recs if not r.transcribed]
                if not recs:
                    return
        want = self.chk_srt.isChecked() if want_srt is None else want_srt
        cfg = self.cfg
        engine = make_engine(cfg)
        for r in recs:
            self.model.set_overlay(r.rel.as_posix(), "Queued")

        def job(ctx: JobContext):
            try:
                res = transcribe_all(ctx)
            finally:
                engine.close()
            if res[0] and cfg.post_transcribe_cmd.strip() and not ctx.cancel.is_set():
                ctx.progress(0, "Running post-transcribe command")
                run_post_hook(cfg, ctx.log, ctx.cancel)
            return res

        def transcribe_all(ctx: JobContext):
            ok = failed = 0
            for i, r in enumerate(recs):
                if ctx.cancel.is_set():
                    break
                key = r.rel.as_posix()
                ctx.overall(i, len(recs), r.name)
                last = [0.0]

                def prog(f, msg, key=key):
                    ctx.progress(f, f"{r.name}: {msg}")
                    if f - last[0] >= 0.01 or f >= 1:
                        last[0] = f
                        ctx.item_state(key, f"{msg} {int(f * 100)}%" if msg != "Done" else "")
                try:
                    if not r.source.exists():
                        raise EngineError("recording is on a drive that is not connected")
                    t0 = time.time()
                    transcribe_one(cfg, engine, r, want, prog, ctx.cancel)
                    ctx.item_state(key, "")
                    ctx.log(f"✔ {r.rel} ({time.time() - t0:.0f}s, {engine.model_label()})")
                    ok += 1
                except Cancelled:
                    ctx.item_state(key, "")
                    break
                except Exception as e:  # keep going with the rest of the queue
                    failed += 1
                    ctx.item_state(key, "Failed")
                    ctx.log(f"✘ {r.rel}: {e}")
            ctx.overall(len(recs), len(recs), "")
            return ok, failed, ctx.cancel.is_set()

        def done(res):
            ok, failed, cancelled = res
            for r in recs:
                if self.model.overlay.get(r.rel.as_posix()) != "Failed":
                    self.model.set_overlay(r.rel.as_posix(), "")
            msg = f"Transcribed {ok}" + (f", {failed} failed (see Log)" if failed else "") + \
                  (" · cancelled" if cancelled else "")
            self.statusBar().showMessage(msg, 15000)
            self.log(msg)
            if failed:
                self.btn_log.setChecked(True)
            if ok and self.cfg.owui_auto:
                self.push_owui([r for r in recs if r.txt])
            self.start_scan(then=lambda _: self._after_transcribe(ok, then, cancelled))
        self.run_job(f"Transcribing {len(recs)} recording(s)" + (" + SRT" if want else ""), job, done)

    def _after_transcribe(self, ok, then, cancelled):
        if cancelled:
            return
        if then:
            then()
        elif ok and self._sync_needed_quick():
            if QMessageBox.question(self, APP_NAME, f"Transcribed {ok} recording(s). Sync the folders now?") \
                    == QMessageBox.Yes:
                self.start_sync()

    def _sync_needed_quick(self) -> bool:
        return (self.cfg.sync_transcripts and len(self.cfg.transcript_roots()) > 1) or \
               (self.cfg.sync_audio and len(self.cfg.audio_roots()) > 1)

    # ================================================================ sync
    def sync_clicked(self):
        recs = self.model.recs
        pending = [r for r in recs if r.pending]
        nosrt = [r for r in recs if r.transcribed and not r.srt]
        if pending or nosrt:
            eng = make_engine(self.cfg)
            ok, _ = eng.available()
            if ok:
                box = QMessageBox(self)
                box.setWindowTitle(APP_NAME)
                box.setIcon(QMessageBox.Question)
                parts = []
                if pending:
                    parts.append(f"{len(pending)} recording(s) have no transcript")
                if nosrt:
                    parts.append(f"{len(nosrt)} transcript(s) have no SRT subtitles")
                box.setText(" and ".join(parts) + ".")
                box.setInformativeText(f"Generate transcripts and SRTs with {eng.model_label()} first, "
                                       "then sync?")
                b_all = box.addButton("Transcribe + SRT, then sync", QMessageBox.AcceptRole)
                b_new = box.addButton("Only new ones, then sync", QMessageBox.AcceptRole) if nosrt and pending else None
                b_sync = box.addButton("Just sync", QMessageBox.DestructiveRole)
                box.addButton(QMessageBox.Cancel)
                box.setDefaultButton(b_all)
                box.exec()
                clicked = box.clickedButton()
                if clicked == b_all:
                    self.transcribe(pending + nosrt, want_srt=True, then=self.start_sync)
                    return
                if b_new is not None and clicked == b_new:
                    self.transcribe(pending, want_srt=True, then=self.start_sync)
                    return
                if clicked != b_sync:
                    return
        self.start_sync()

    def start_sync(self, confirm: bool | None = None, then=None):
        cfg = self.cfg
        confirm = cfg.confirm_sync_plan if confirm is None else confirm

        def plan_job(ctx: JobContext):
            ctx.progress(0, "Comparing folders")
            return build_plan(cfg)

        def planned(plan: Plan):
            self.log(plan.summary())
            if not plan.actions:
                self.statusBar().showMessage("Everything is already in sync.", 8000)
                if then:
                    then()
                return
            if confirm or plan.space_problems:
                if not self._confirm_plan(plan):
                    return
            self._run_sync(plan, then)
        self.run_job("Planning sync", plan_job, planned)

    def _confirm_plan(self, plan: Plan) -> bool:
        dlg = QDialog(self)
        dlg.setWindowTitle("Sync plan")
        dlg.resize(760, 480)
        lay = QVBoxLayout(dlg)
        head = QLabel(plan.summary().replace("\n", "<br>"))
        head.setTextFormat(Qt.RichText)
        lay.addWidget(head)
        lst = QPlainTextEdit()
        lst.setReadOnly(True)
        lst.setPlainText("\n".join(
            f"{'REPLACE' if a.replace else 'copy   '}  {a.src.rel}   {a.src.root} → {a.dst_root}  ({human(a.bytes)})"
            for a in plan.actions[:5000]))
        lay.addWidget(lst, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Start sync")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        return dlg.exec() == QDialog.Accepted

    def _run_sync(self, plan: Plan, then=None):
        cfg = self.cfg

        def job(ctx: JobContext):
            t0 = time.time()

            def prog(done, total, label):
                ctx.progress(done / total if total else 1, label)
                el = max(0.001, time.time() - t0)
                ctx.overall(int(done / 1_048_576), max(1, int(total / 1_048_576)),
                            f"{label}  ·  {human(done / el)}/s")
            return execute(plan, cfg, prog, ctx.cancel)

        def done(errors):
            self.bar_all.setFormat("%p%")
            if errors:
                self.log("\n".join(errors))
                QMessageBox.warning(self, APP_NAME, f"Sync finished with {len(errors)} error(s). See Log.")
                self.btn_log.setChecked(True)
            else:
                self.statusBar().showMessage(f"Synced {len(plan.actions)} file(s), {human(plan.total_bytes)}.", 15000)
            self.start_scan(then=(lambda _: then()) if then else None)
        self.bar_all.setFormat("%v / %m MB")
        self.run_job(f"Syncing {len(plan.actions)} file(s)", job, done)

    # ================================================================ automation
    def run_auto(self, why: str):
        self.log(f"Auto run: {why}")

        def after_scan(recs):
            pending = [r for r in recs if r.pending]
            ok, _ = make_engine(self.cfg).available()
            nxt = lambda: self.start_sync(confirm=False, then=lambda: self._notify("Rambler", "Transcribe and sync finished."))
            if pending and ok:
                self.transcribe(pending, want_srt=self.cfg.generate_srt, then=nxt)
            else:
                nxt()
        self.start_scan(then=after_scan)

    def _notify(self, title, body):
        self.statusBar().showMessage(body, 15000)
        if shutil.which("notify-send") and not self.isActiveWindow():
            subprocess.Popen(["notify-send", "-a", APP_NAME, "-i", "audio-input-microphone", title, body])

    # ================================================================ drag and drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()
            self.overlay.setGeometry(self.centralWidget().rect().adjusted(20, 20, -20, -20))
            self.overlay.raise_()
            self.overlay.show()

    def dragLeaveEvent(self, e):
        self.overlay.hide()

    def dropEvent(self, e):
        self.overlay.hide()
        paths = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        e.acceptProposedAction()
        QTimer.singleShot(0, lambda: self.add_paths(paths))

    def _add_files(self):
        from PySide6.QtWidgets import QFileDialog
        files, _ = QFileDialog.getOpenFileNames(self, "Add recordings", str(Path.home()),
                                                "Audio (*.mp3 *.wav *.flac *.m4a *.ogg *.opus *.aac *.aiff *.mp4 *.webm)")
        if files:
            self.add_paths([Path(f) for f in files])

    def add_paths(self, paths: list[Path]):
        if self.busy():
            QMessageBox.information(self, APP_NAME, "Rambler is busy; drop the files again when the current job ends.")
            return
        items = expand_drops(paths)
        if not items:
            QMessageBox.information(self, APP_NAME, "No audio files in what was dropped.")
            return
        roots = self.cfg.audio_roots()
        if not roots:
            QMessageBox.warning(self, APP_NAME, "No recording folder is connected.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Add recordings")
        lay = QVBoxLayout(dlg)
        total = sum(src.stat().st_size for src, _ in items)
        dest = roots[0] / self.cfg.incoming_subdir if self.cfg.incoming_subdir else roots[0]
        lay.addWidget(QLabel(f"Add {len(items)} recording(s) ({human(total)}) to\n{dest}"))
        eng = make_engine(self.cfg)
        eng_ok, _ = eng.available()
        c_tr = QCheckBox("Transcribe them now")
        c_tr.setChecked(eng_ok)
        c_tr.setEnabled(eng_ok)
        c_srt = QCheckBox(f"Generate SRT subtitles with the best available model ({eng.model_label()})")
        c_srt.setChecked(eng_ok and self.chk_srt.isChecked())
        c_srt.setEnabled(eng_ok)
        c_tr.toggled.connect(c_srt.setEnabled)
        n_other = len(self.cfg.audio_dirs) - 1
        c_sync = QCheckBox(f"Then sync to the other {n_other} recording folder(s) and transcript folders")
        c_sync.setChecked(True)
        for c in (c_tr, c_srt, c_sync):
            lay.addWidget(c)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Add")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        do_tr, do_srt, do_sync = c_tr.isChecked(), c_srt.isChecked(), c_sync.isChecked()
        cfg = self.cfg

        def job(ctx: JobContext):
            return import_files(cfg, items, ctx.cancel, lambda d, t, s: (ctx.overall(d, t, s), ctx.progress(d / max(1, t), s)))

        def imported(rels: list[PurePosixPath]):
            self.log(f"Imported {len(rels)} file(s) into {dest}")
            wanted = {r.as_posix() for r in rels}

            def after_scan(recs):
                new = [r for r in recs if r.rel.as_posix() in wanted]
                if new:
                    self._reselect(new[0].rel)
                sync = (lambda: self.start_sync(confirm=False)) if do_sync else None
                todo = [r for r in new if r.pending or (do_srt and not r.srt)]
                if do_tr and todo:
                    self.transcribe(todo, want_srt=do_srt, then=sync or (lambda: None))
                elif sync:
                    sync()
            self.start_scan(then=after_scan)
        self.run_job(f"Adding {len(items)} recording(s)", job, imported)


    # ================================================================ search
    def _build_search_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 4, 4, 4)
        row = QHBoxLayout()
        self.q = QLineEdit()
        self.q.setPlaceholderText('Search every transcript…   "exact phrase" works, last word matches as a prefix')
        self.q.setClearButtonEnabled(True)
        self.q_speaker = QComboBox()
        self.q_speaker.addItem("Any speaker", "")
        self.q_speaker.setMinimumWidth(140)
        self.q_tag = QComboBox()
        self.q_tag.addItem("Any tag", "")
        self.q_tag.setMinimumWidth(110)
        row.addWidget(self.q, 1)
        row.addWidget(self.q_speaker)
        row.addWidget(self.q_tag)
        lay.addLayout(row)
        self.results = QTreeWidget()
        self.results.setRootIsDecorated(False)
        self.results.setAlternatingRowColors(True)
        self.results.setHeaderLabels(["Recording", "Time", "Speaker", "Match"])
        self.results.setColumnWidth(0, 200)
        self.results.setColumnWidth(1, 60)
        self.results.setColumnWidth(2, 90)
        self.results.itemActivated.connect(self._open_hit)
        self.results.itemDoubleClicked.connect(self._open_hit)
        lay.addWidget(self.results, 1)
        self.search_status = QLabel("")
        lay.addWidget(self.search_status)
        self._q_timer = QTimer(self)
        self._q_timer.setSingleShot(True)
        self._q_timer.setInterval(250)
        self._q_timer.timeout.connect(self._run_search)
        self.q.textChanged.connect(lambda: self._q_timer.start())
        self.q_speaker.currentIndexChanged.connect(self._run_search)
        self.q_tag.currentIndexChanged.connect(self._run_search)
        return w

    def start_indexing(self):
        if self._index_job is not None and self._index_job.isRunning():
            self._index_again = True
            return
        self._index_again = False
        recs = list(self.model.recs)
        idx = self.index

        def fn(job):
            return idx.update(recs, lambda d, t: job.progress.emit(d, t), job.cancel)
        job = BgWorker(fn, self)
        job.progress.connect(lambda d, t: self.search_status.setText(f"Indexing transcripts… {d}/{t}"))
        job.log.connect(self.log)
        job.result.connect(self._indexed)
        self._index_job = job
        job.start()

    def _indexed(self, n):
        self._index_job = None
        info = self.index.doc_info()
        self.model.set_info(info)
        self._refresh_speakers()
        self.search_status.setText(f"{len(info)} transcripts searchable.")
        if n:
            self.log(f"Search index updated ({n} transcript(s)).")
            if self.q.text().strip() or self.q_speaker.currentData():
                self._run_search()
        if getattr(self, "_index_again", False):
            self.start_indexing()

    def _refresh_speakers(self):
        cur = self.q_speaker.currentData()
        self.q_speaker.blockSignals(True)
        self.q_speaker.clear()
        self.q_speaker.addItem("Any speaker", "")
        for sp in self.index.all_speakers():
            self.q_speaker.addItem(sp, sp)
        i = self.q_speaker.findData(cur)
        self.q_speaker.setCurrentIndex(max(0, i))
        self.q_speaker.blockSignals(False)

    def _run_search(self):
        q, spk = self.q.text(), self.q_speaker.currentData() or ""
        self.results.clear()
        tag = self.q_tag.currentData() or ""
        if not q.strip() and not spk:
            if tag:
                n = len(self.tags.recordings_with(tag))
                self.search_status.setText(f"Type words to search the {n} recording(s) tagged '{tag}'. "
                                           "To list them, pick the tag in the Library's filter.")
            else:
                self.search_status.setText(f"{len(self.model.info)} transcripts searchable.")
            return
        hits = self.index.search(q, spk, limit=5000 if tag else 500)
        if tag:
            keep = self.tags.recordings_with(tag)
            hits = [h for h in hits if h.rel in keep][:500]
        by_rel = {r.rel.as_posix(): r for r in self.model.recs}
        for h in hits:
            name = by_rel[h.rel].name if h.rel in by_rel else h.rel
            it = QTreeWidgetItem([name, fmt_time(int(h.start * 1000)), h.speaker, ""])
            it.setData(0, Qt.UserRole, (h.rel, h.start))
            it.setToolTip(0, h.rel)
            self.results.addTopLevelItem(it)
            lab = QLabel(h.snippet.replace("\n", " "))
            lab.setTextFormat(Qt.RichText)
            lab.setStyleSheet(f"background: transparent; padding-left: 2px; "
                              f"color: {QApplication.palette().text().color().name()};")
            self.results.setItemWidget(it, 3, lab)
        n_rec = len({h.rel for h in hits})
        more = " (showing the first 500)" if len(hits) >= 500 else ""
        self.search_status.setText(f"{len(hits)} match(es) in {n_rec} recording(s){more}. "
                                   "Double-click one to play from there.")

    def _open_hit(self, item, _col=0):
        rel, start = item.data(0, Qt.UserRole)
        for r in self.model.recs:
            if r.rel.as_posix() == rel:
                self._select_rel(rel)
                if getattr(self, "_player_rec", None) is not r:
                    self._load_player(r)
                self.player.seek_seconds(start)
                return

    # ================================================================ corrections
    def _on_transcript_edited(self, t, new_words):
        r = getattr(self, "_player_rec", None)
        if r is not None:
            try:
                self.index.reindex([r])
            except Exception as e:
                self.log(f"Search index: {e}")
            self.model.set_info(self.index.doc_info())
            self._refresh_speakers()
        self.statusBar().showMessage("Transcript saved (txt, srt and json). It syncs to your other drives "
                                     "on the next sync.", 8000)
        have = {w.strip().lower() for w in self.cfg.hotwords.split(",") if w.strip()}
        cands = [w for w in dict.fromkeys(new_words) if len(w) > 2 and w.lower() not in have
                 and any(ch.isalpha() for ch in w)]
        if cands and self.cfg.engine != "whisper.cpp":
            self._offer_hotwords(cands)
        if r is not None and self.cfg.owui_auto:
            self.push_owui([r])

    def _offer_hotwords(self, words):
        dlg = QDialog(self)
        dlg.setWindowTitle("Remember these spellings?")
        lay = QVBoxLayout(dlg)
        lab = QLabel("Add these to your hotwords so Whisper gets them right next time?")
        lab.setWordWrap(True)
        lay.addWidget(lab)
        boxes = []
        for w in words[:12]:
            cb = QCheckBox(w)
            cb.setChecked(w[:1].isupper())       # names are the usual culprits
            boxes.append(cb)
            lay.addWidget(cb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Add")
        bb.button(QDialogButtonBox.Cancel).setText("Not now")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        add = [cb.text() for cb in boxes if cb.isChecked()]
        if add:
            cur = [w.strip() for w in self.cfg.hotwords.split(",") if w.strip()]
            self.cfg.hotwords = ", ".join(cur + add)
            self.cfg.save()
            self.log("Added to hotwords: " + ", ".join(add))

    # ================================================================ Open WebUI
    def push_owui(self, recs, force_log=False):
        if not (self.cfg.owui_url and self.cfg.owui_key and self.cfg.owui_knowledge):
            if force_log:
                QMessageBox.information(self, APP_NAME, "Set up Open WebUI in Settings first.")
            return
        from .. import openwebui
        cfg = self.cfg
        recs = list(recs)

        def fn(job):
            return openwebui.push(cfg, recs, job.log.emit, job.cancel)
        job = BgWorker(fn, self)
        job.log.connect(self.log)

        def done(res):
            if res:
                sent, failed = res
                if sent or failed or force_log:
                    self.statusBar().showMessage(f"Open WebUI: {sent} sent" + (f", {failed} failed (see Log)"
                                                                              if failed else ""), 10000)
            self._bg.discard(job)
        job.result.connect(done)
        self._bg.add(job)
        job.start()

    # ================================================================ theme
    def _toggle_theme(self):
        self.cfg.theme = "light" if theme.is_dark() else "dark"
        self.cfg.save()
        self.apply_theme()

    def apply_theme(self):
        from PySide6.QtWidgets import QApplication
        theme.apply(QApplication.instance(), self.cfg.theme)
        dark = theme.is_dark()
        self.act_theme.setText("☀ Light" if dark else "☾ Dark")
        self.act_theme.setToolTip("Switch to light mode" if dark else "Switch to dark mode")
        self._refresh_drive_bar()
        self._refresh_engine()
        self.player.restyle()
        if hasattr(self, "results") and self.results.topLevelItemCount():
            self._run_search()
        self.model.refresh()

    def _system_scheme_changed(self, *_):
        if self.cfg.theme == "system":
            self.apply_theme()


    # ================================================================ tags
    def _tags_stamp(self) -> float:
        from ..tags import FILE
        best = 0.0
        for root in self.cfg.transcript_roots():
            try:
                best = max(best, (root / FILE).stat().st_mtime)
            except OSError:
                pass
        return best

    def _fresh_tags(self):
        """Pick up tag edits made on disk (another machine, a script) before changing anything."""
        if self.cfg.transcript_roots() and self._tags_stamp() != getattr(self, "_tags_seen", None):
            self._load_tags()

    def _load_tags(self):
        self._tags_seen = self._tags_stamp()
        self.tags = TagStore.load(self.cfg)
        self.model.set_tags(self.tags)
        self._refresh_tag_filter()
        self.proxy.invalidateFilter()

    def _save_tags(self) -> bool:
        try:
            self.tags.save(self.cfg)
        except (OSError, RuntimeError) as e:
            QMessageBox.warning(self, APP_NAME, f"Couldn't save tags:\n{e}")
            return False
        self._tags_seen = self._tags_stamp()
        self.model.set_tags(self.tags)
        self._refresh_tag_filter()
        self.proxy.invalidateFilter()
        return True

    def _refresh_tag_filter(self):
        from .library_model import _dot
        cur = self.tag_filter.currentData()
        self.tag_filter.blockSignals(True)
        self.tag_filter.clear()
        self.tag_filter.addItem("All tags", "")
        for t in self.tags.names():
            self.tag_filter.addItem(_dot(self.tags.color(t)), t, t)
        if self.tags.names():
            self.tag_filter.addItem("Untagged", "\0untagged")
        i = self.tag_filter.findData(cur)
        self.tag_filter.setCurrentIndex(max(0, i))
        self.tag_filter.blockSignals(False)
        if hasattr(self, "q_tag"):
            cur = self.q_tag.currentData()
            self.q_tag.blockSignals(True)
            self.q_tag.clear()
            self.q_tag.addItem("Any tag", "")
            for t in self.tags.names():
                self.q_tag.addItem(_dot(self.tags.color(t)), t, t)
            self.q_tag.setCurrentIndex(max(0, self.q_tag.findData(cur)))
            self.q_tag.blockSignals(False)

    def _tag_menu(self, menu: QMenu):
        from .library_model import _dot
        recs = self.selected() or ([self._current_rec()] if self._current_rec() else [])
        rels = [r.rel.as_posix() for r in recs]
        n = len(rels)
        for t in self.tags.names():
            a = menu.addAction(_dot(self.tags.color(t)), t)
            a.setCheckable(True)
            have = sum(1 for rel in rels if t in self.tags.of(rel))
            a.setChecked(have == n and n > 0)
            if 0 < have < n:
                a.setText(f"{t}  (some)")
            a.toggled.connect(lambda on, t=t: self._tag(rels, t, on))
        if self.tags.names():
            menu.addSeparator()
        menu.addAction("New tag…", lambda: self._new_tag(rels))
        menu.addAction("Manage tags…", self.manage_tags)

    def _tag(self, rels, tag, on):
        self._fresh_tags()
        self.tags.assign(rels, tag, on)
        self._save_tags()

    def _new_tag(self, rels=None):
        name, ok = QInputDialog.getText(self, "New tag", "Tag name (e.g. Work, Personal):")
        if not ok or not name.strip():
            return
        self._fresh_tags()
        tag = self.tags.create(name)
        if rels:
            self.tags.assign(rels, tag, True)
        self._save_tags()

    def manage_tags(self):
        from .tag_dialog import TagDialog
        self._fresh_tags()
        dlg = TagDialog(self.tags, self)
        if dlg.exec() == QDialog.Accepted:
            self.tags = dlg.result_store
            self._save_tags()

    # ================================================================ player / selection
    def _current_rec(self) -> Recording | None:
        idx = self.table.currentIndex()
        if not idx.isValid():
            return None
        return self.model.rec_at(self.proxy.mapToSource(idx))

    def _reselect(self, rel: PurePosixPath):
        for r in self.model.recs:
            if r.rel == rel:
                if self._select_rel(rel):
                    # refresh transcript panel if it changed, without interrupting playback of the same file
                    same = self.player.screen.title.text() == str(r.rel)
                    if same:
                        self._player_rec = r          # fresh object from the rescan
                    t = self.player.transcript
                    stale = (r.srt or r.meta) and not (t and t.timed)
                    if (not same or stale) and self.player.player.playbackState() != QMediaPlayer.PlayingState:
                        self._load_player(r, keep_position=same)
                return

    def _on_current(self, cur, prev, autoplay=False):
        if not cur.isValid():
            return
        r = self.model.rec_at(self.proxy.mapToSource(cur))
        if r is not None:
            self._load_player(r, autoplay)

    def _load_player(self, r: Recording, autoplay=False, keep_position=False):
        src = next((loc / r.rel for loc in r.locations if (loc / r.rel).exists()), None)
        summary = self.model.info.get(r.rel.as_posix(), ("", ""))[0] or read_summary(r)
        self._player_rec = r
        self.player.load(src, str(r.rel), Transcript.for_recording(r), summary, autoplay, keep_position)

    def _context_menu(self, pos):
        r = self._current_rec()
        if not r:
            return
        m = QMenu(self)
        m.addAction("Play", lambda: self._load_player(r, True))
        m.addAction("Transcribe selected", lambda: self.transcribe(self.selected(), force=True))
        m.addAction("Transcribe selected (with SRT)", lambda: self.transcribe(self.selected(), want_srt=True, force=True))
        m.addSeparator()
        self._tag_menu(m.addMenu("Tags"))
        m.addSeparator()
        m.addAction("Open containing folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(r.source.parent))))
        if r.txt:
            m.addAction("Open transcript", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(r.txt))))
        if self.cfg.owui_url and self.cfg.owui_knowledge:
            m.addAction("Send to Open WebUI", lambda: self.push_owui(self.selected(), force_log=True))
        if r.srt and shutil.which("vlc"):
            m.addAction("Open in VLC", lambda: subprocess.Popen(["vlc", str(r.source), "--sub-file", str(r.srt)]))
        m.exec(self.table.viewport().mapToGlobal(pos))

    def closeEvent(self, e):
        if self.busy():
            if QMessageBox.question(self, APP_NAME, "A job is still running. Cancel it and quit?") != QMessageBox.Yes:
                e.ignore()
                return
            self.worker.cancel()
            self.worker.wait(10000)
        for job in [self._index_job, *self._bg]:
            if job is not None and job.isRunning():
                job.cancel.set()
                job.wait(5000)
        e.accept()
