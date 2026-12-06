"""Headless GUI smoke test: scan -> transcribe (fake engine) -> sync -> player with subtitles -> screenshots."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
tmp = Path(tempfile.mkdtemp(prefix="rambler-gui-"))
os.environ["XDG_CONFIG_HOME"] = str(tmp / "config")
os.environ["XDG_DATA_HOME"] = str(tmp / "data")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rambler.config import Config  # noqa: E402

FAKE = Path(__file__).with_name("fake_whisper_cli.py")
out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")


def tone(p, secs):
    p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=330:duration={secs}", str(p)], check=True)


dirs = {n: tmp / n for n in ("Drive A/Recordings", "Drive B/Recordings",
                             "Drive A/Transcripts", "Drive B/Transcripts")}
for d in dirs.values():
    d.mkdir(parents=True)
A, B, T1, T2 = dirs.values()
for i, name in enumerate(["261114_0001.wav", "261114_0002.wav", "261115_0001.wav", "2026-11-10 morning.mp3"]):
    tone((A if i % 2 == 0 else B) / name, 6 + i * 3)
(tmp / "models").mkdir()
(tmp / "models" / "ggml-large-v3.bin").write_bytes(b"x")
(tmp / "models" / "ggml-large-v3-turbo.bin").write_bytes(b"x")
Config(audio_dirs=[str(A), str(B), "/media/user/Drive C/Recordings"],
       transcript_dirs=[str(T1), str(T2)], whisper_cpp_bin=str(FAKE), models_dir=str(tmp / "models"),
       confirm_sync_plan=False).save()

app = QApplication(sys.argv)
from rambler.gui.main_window import MainWindow  # noqa: E402

w = MainWindow()
w.resize(1400, 860)
w.show()


def wait_idle(timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents(QEventLoop.AllEvents, 50)
        if not w.busy() and time.time() - t0 > 0.5:
            # allow chained jobs to start
            for _ in range(10):
                app.processEvents(QEventLoop.AllEvents, 20)
                time.sleep(0.02)
            if not w.busy():
                return
        time.sleep(0.02)
    raise SystemExit("timeout")


wait_idle()
print("scanned:", [(r.name, r.status(), len(r.locations)) for r in w.model.recs])
w.grab().save(str(out_dir / "rambler-1-before.png"))

pending = [r for r in w.model.recs if not r.transcribed]
w.transcribe(pending, want_srt=True, then=lambda: w.start_sync(confirm=False))
# capture mid-job
for _ in range(40):
    app.processEvents(QEventLoop.AllEvents, 20)
    time.sleep(0.02)
w.grab().save(str(out_dir / "rambler-2-working.png"))
wait_idle()
wait_idle()
print("after:", [(r.name, r.status(), len(r.locations)) for r in w.model.recs])
assert all(r.srt for r in w.model.recs), "missing srt"
assert all(len(r.locations) == 2 for r in w.model.recs), "not synced"
assert sorted(p.name for p in T2.iterdir()) == sorted(p.name for p in T1.iterdir())

w.table.setCurrentIndex(w.proxy.index(1, 0))
app.processEvents()
w.player.player.play()
t0 = time.time()
while time.time() - t0 < 4:
    app.processEvents(QEventLoop.AllEvents, 50)
    time.sleep(0.02)
pos = w.player.player.position()
print("player position ms:", pos, "state:", w.player.player.playbackState(), "error:", w.player.player.errorString())
# force a subtitle on screen regardless of audio output availability in the sandbox
w.player._on_position(4500)
w.player._on_duration(12000) if w.player.player.duration() == 0 else None
app.processEvents()
w.grab().save(str(out_dir / "rambler-3-player.png"))
print("subtitle shown:", w.player.screen.sub.text())
print("log:\n" + w.logview.toPlainText())
# ---- TASCAM X8 plugged in as a card reader
from rambler import recorders as R  # noqa: E402
card = tmp / "media" / "X8"
tone(card / "SOUND" / "261121_0001.wav", 5)
(card / "UTILITY").mkdir(parents=True)
unmounted = []
R.LEDGER = tmp / "ledger.json"
R.list_mounts = lambda: [R.Mount(card, "/dev/sdz1", "1234-ABCD", "X8", "exfat")]
R.unmount = lambda m, log: (unmounted.append(m), log("unmounted (test)"), True)[-1]
w._poll_drives()
chip_texts = lambda: [w.drive_bar.itemAt(i).widget().text() for i in range(w.drive_bar.count())
                      if w.drive_bar.itemAt(i).widget()]
print("chips while working:", [c for c in chip_texts() if "TASCAM" in c])
for _ in range(6):
    wait_idle()
names = {r.rel.as_posix(): r for r in w.model.recs}
x8 = names.get("2026/261121_0001.wav")
print("x8:", x8 and (x8.status(), len(x8.locations)), "unmounted:", bool(unmounted))
assert x8 and x8.srt and len(x8.locations) == 2 and unmounted
assert (B / "2026" / "261121_0001.wav").exists() and (T2 / "2026" / "261121_0001.srt").exists()
w.grab().save(str(out_dir / "rambler-4-x8.png"))
for _ in range(3):
    app.processEvents()
print("chips after:", [c for c in chip_texts() if "TASCAM" in c])
assert any("safe to switch back" in c for c in chip_texts())
w._poll_drives()   # still mounted: must not re-trigger
assert not w.busy()
print("log tail:\n" + "\n".join(w.logview.toPlainText().splitlines()[-14:]))

from rambler.gui.settings import SettingsDialog  # noqa: E402
from PySide6.QtWidgets import QTabWidget  # noqa: E402
d = SettingsDialog(w.cfg, w)
d.findChild(QTabWidget).setCurrentIndex(4)
d.show()
app.processEvents()
d.grab().save(str(out_dir / "rambler-5-recorders.png"))
assert d.collect().recorders[0]["label"] == "X8"
tabs = d.findChild(QTabWidget)
tabs.setCurrentIndex(1)
for eng in ("whisper.cpp", "faster-whisper"):
    d.engine.setCurrentIndex(d.engine.findData(eng))
    app.processEvents()
    assert d._tf.isRowVisible(d.hotwords) == (eng == "faster-whisper")
    assert d._tf.isRowVisible(d.extra) == (eng == "whisper.cpp")
    d.grab().save(str(out_dir / f"rambler-6-settings-{eng}.png"))
d.close()

# ---- word-level JSON, summary, search, corrections, speakers, themes
import json  # noqa: E402
import time as _time  # noqa: E402


def wait_index(timeout=30):
    t0 = _time.time()
    while _time.time() - t0 < timeout:
        app.processEvents(QEventLoop.AllEvents, 50)
        if not w.busy() and w._index_job is None:
            for _ in range(5):
                app.processEvents()
            return
        _time.sleep(0.02)
    raise SystemExit("index timeout")


rec_j = [r for r in w.model.recs if r.name == "261115_0001.wav"][0]
jpath = rec_j.meta
words = "Today I walked down to the river with Jordon and we talked about the old house".split()
segs = []
t0 = 0.4
for k in range(0, len(words), 8):
    chunk = words[k:k + 8]
    ws = [{"w": " " + x, "s": round(t0 + i * 0.6, 2), "e": round(t0 + (i + 1) * 0.6, 2),
           "p": 0.32 if x == "Jordon" else 0.97} for i, x in enumerate(chunk)]
    segs.append({"start": ws[0]["s"], "end": ws[-1]["e"], "text": " ".join(chunk),
                 "logprob": -0.3, "words": ws})
    t0 = ws[-1]["e"] + 0.3
meta = json.loads(jpath.read_text())
meta["segments"] = segs
jpath.write_text(json.dumps(meta))
jpath.with_suffix(".summary").write_text("A walk to the river, thinking about the old house.")
w.start_scan()
wait_idle()
wait_index()
assert w.model.info["261115_0001.wav"][0].startswith("A walk to the river")

w.left_tabs.setCurrentIndex(1)
w.q.setText("river")
w._run_search()
assert w.results.topLevelItemCount() == 1, w.results.topLevelItemCount()
w._open_hit(w.results.topLevelItem(0))
app.processEvents()
assert w._player_rec.name == "261115_0001.wav" and w.player.transcript.source == "json"
w.player.player.pause()
w.player._on_duration(12000)
w.player._on_position(int((segs[1]["words"][0]["s"] + 0.1) * 1000))   # inside "Jordon"'s line, first word
app.processEvents()
sub = w.player.screen.sub.text()
assert "#8ec5ff" in sub and "underline" in sub, sub                    # current word + unsure "Jordon"
for mode in ("dark", "light"):
    w.cfg.theme = mode
    w.apply_theme()
    app.processEvents()
    w.grab().save(str(out_dir / f"rambler-7-search-{mode}.png"))

# correct "Jordon" -> "Jordan", tag a speaker, and check files + index follow
w.left_tabs.setCurrentIndex(0)
t = w.player.transcript
row = next(i for i, sg in enumerate(t.segments) if "Jordon" in sg.text)
new = t.edit(row, t.segments[row].text.replace("Jordon", "Jordan"))
assert new == ["Jordan"]
w.player._apply_speaker([0, row], "Alex")         # saves and emits edited (with no new words)
app.processEvents()
assert "Jordan" in (jpath.with_suffix(".txt")).read_text()
assert "[Alex] " in jpath.with_suffix(".srt").read_text()
assert w.index.search("jordan") and not w.index.search("jordon")
assert w.model.info["261115_0001.wav"][1] == "Alex" and "Alex" in w.index.all_speakers()
w.player._on_position(int((segs[0]["words"][2]["s"] + 0.1) * 1000))
app.processEvents()
w.cfg.theme = "dark"
w.apply_theme()
app.processEvents()
w.grab().save(str(out_dir / "rambler-8-player-dark.png"))
w.cfg.theme = "light"
w.apply_theme()
app.processEvents()
w.grab().save(str(out_dir / "rambler-8-player-light.png"))
print("search/edit/theme ok")

# ---- an unknown Zoom H6 card appears: Rambler recognises it, asks, imports, groups the take
from PySide6.QtWidgets import QMessageBox  # noqa: E402
h6 = tmp / "media" / "H6_SD"
for part in ("LR", "Tr1", "BU"):
    tone(h6 / "FOLDER01" / "ZOOM0007" / f"ZOOM0007_{part}.WAV", 4)
asked = []


def fake_exec(box):
    asked.append(box.text())
    box.defaultButton().click()
    return 0


QMessageBox.exec = fake_exec
R.list_mounts = lambda: [R.Mount(card, "/dev/sdz1", "1234-ABCD", "X8", "exfat"),
                         R.Mount(h6, "/dev/sdq1", "7777-AAAA", "H6_SD", "vfat")]
w._poll_drives()
for _ in range(6):
    wait_idle()
print("asked:", asked)
assert asked and "Zoom recorder card" in asked[0]
assert any(r.get("profile") == "zoom" for r in w.cfg.recorders)
zoom = [r for r in w.model.recs if "ZOOM0007" in r.name]
assert len(zoom) == 3 and all(r.name[:6].isdigit() for r in zoom), [r.name for r in zoom]
lr = next(r for r in zoom if r.name.endswith("_LR.WAV"))
assert lr.transcribed and all(r.mix is lr for r in zoom if r is not lr)
w._poll_drives()
assert len(asked) == 1                      # not asked again while it stays plugged in
print("new card ok")

# a recording that failed earlier and then gets a transcript (retry, or another tool) stops saying Failed
victim = next(r for r in w.model.recs if r.transcribed)
w.model.set_overlay(victim.rel.as_posix(), "Failed")
assert w.model.status_of(victim) != "Failed"
w.start_scan()
wait_idle()
assert victim.rel.as_posix() not in w.model.overlay
print("stale failed ok")

# ---- multitrack takes nest under their mix; the toggle flattens them
for part, secs in (("MIX", 5), ("1-2", 5), ("3-4", 5)):
    tone(A / f"261121_0009_{part}.wav", secs)
w.start_scan()
wait_idle()
mix_idx = w.proxy.mapFromSource(w.model.index_of("261121_0009_MIX.wav"))
assert mix_idx.isValid() and not mix_idx.parent().isValid()
assert w.proxy.rowCount(mix_idx) == 2, w.proxy.rowCount(mix_idx)
assert "3 files" in w.proxy.data(mix_idx)
w.table.expand(mix_idx)
w._select_rel("261121_0009_3-4.wav")
assert w._current_rec().name == "261121_0009_3-4.wav"
w.chk_group.setChecked(False)
assert w.proxy.rowCount(w.proxy.mapFromSource(w.model.index_of("261121_0009_MIX.wav"))) == 0
assert w._current_rec().name == "261121_0009_3-4.wav"          # selection survives the switch
w.chk_group.setChecked(True)
assert w.cfg.group_takes and Config.load().group_takes

# ---- tags: create, assign to several, filter, chips, saved to every transcript drive
from rambler.tags import FILE  # noqa: E402
w.tags.create("Work", "#3b82f6")
w.tags.create("Personal", "#22c55e")
w._save_tags()
rels = ["261115_0001.wav", "261114_0001.wav"]
w._tag(rels, "Work", True)
w._tag(["261114_0001.wav", "261121_0009_MIX.wav"], "Personal", True)
assert (T1 / FILE).exists() and (T2 / FILE).read_text() == (T1 / FILE).read_text()
w.tag_filter.setCurrentIndex(w.tag_filter.findData("Work"))
app.processEvents()
shown = []
for row in range(w.proxy.rowCount()):
    shown.append(w.model.rec_at(w.proxy.mapToSource(w.proxy.index(row, 0))).name)
assert sorted(shown) == sorted(rels), shown
w.tag_filter.setCurrentIndex(w.tag_filter.findData("\0untagged"))
app.processEvents()
assert all(not w.tags.of(w.model.rec_at(w.proxy.mapToSource(w.proxy.index(r, 0))).rel.as_posix())
           for r in range(w.proxy.rowCount()))
w.tag_filter.setCurrentIndex(0)
w.search.setText("personal")                                   # free-text filter matches tag names
app.processEvents()
assert {w.model.rec_at(w.proxy.mapToSource(w.proxy.index(r, 0))).name for r in range(w.proxy.rowCount())} \
    == {"261114_0001.wav", "261121_0009_MIX.wav"}
w.search.setText("")
w.start_scan()                                                 # tags survive a rescan (read back from disk)
wait_idle()
assert w.tags.of("261114_0001.wav") == ["Work", "Personal"]
w._select_rel("261121_0009_MIX.wav")
w.table.expand(w.proxy.mapFromSource(w.model.index_of("261121_0009_MIX.wav")))
for mode in ("dark", "light"):
    w.cfg.theme = mode
    w.apply_theme()
    app.processEvents()
    w.grab().save(str(out_dir / f"rambler-9-tags-{mode}.png"))
from rambler.gui.tag_dialog import TagDialog  # noqa: E402
td = TagDialog(w.tags, w)
td.show()
app.processEvents()
td.grab().save(str(out_dir / "rambler-10-tagdialog.png"))
assert td.list.count() == 2
td.close()
# tags written behind Rambler's back (another machine, a script) are picked up, not overwritten
import json as _json  # noqa: E402
data = _json.loads((T1 / FILE).read_text())
data["tags"]["Call"] = "#ec4899"
data["recordings"]["261114_0002.wav"] = ["Call"]
for root in (T1, T2):
    (root / FILE).write_text(_json.dumps(data))
    os.utime(root / FILE, (time.time() + 10, time.time() + 10))
w._tag(["261115_0001.wav"], "Personal", True)
assert w.tags.of("261114_0002.wav") == ["Call"] and "Personal" in w.tags.of("261115_0001.wav")
assert _json.loads((T2 / FILE).read_text())["recordings"]["261114_0002.wav"] == ["Call"]
print("groups and tags ok")

# ---- card plugged in before the library drives: wait, then import once a drive shows up
R.list_mounts = lambda: []
w._poll_drives()
wait_idle()
tone(card / "SOUND" / "261206_0001.wav", 5)
A.rename(A.with_name("Recordings.away"))
B.rename(B.with_name("Recordings.away"))
R.list_mounts = lambda: [R.Mount(card, "/dev/sdy1", "1234-ABCD", "X8", "exfat")]
w._poll_drives()
wait_idle()
assert w._rec_state["TASCAM X8"][0] == "waiting", w._rec_state
assert any("waiting for your drives" in c for c in chip_texts())
A.with_name("Recordings.away").rename(A)
B.with_name("Recordings.away").rename(B)
w._poll_drives()
for _ in range(8):
    wait_idle()
    w._poll_drives()
assert (A / "2026" / "261206_0001.wav").exists() and (T1 / "2026" / "261206_0001.srt").exists(), \
    w.logview.toPlainText()[-2000:]
assert w._rec_state["TASCAM X8"][0] == "done", w._rec_state
print("card before drives ok")
w.close()
