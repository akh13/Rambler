"""Field recorders (e.g. a TASCAM Portacapture X8 in SD CARD READER mode) as import sources.

A recorder is matched by filesystem UUID or volume label when it mounts. New recordings are copied
(never moved, never modified) into the primary recording folder, remembered in a ledger so they aren't
imported twice, and the card can be unmounted afterwards so it's safe to switch the recorder back.
"""
from __future__ import annotations

import fcntl
import fnmatch
import json
import os
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable

from .config import AUDIO_EXTS, DATA_DIR, Config
from .library import walk_files
from . import profiles
from .pipeline import unique_dest
from .syncer import copy_file

LEDGER = DATA_DIR / "imported.json"
LOCK = DATA_DIR / "pipeline.lock"


@dataclass
class Recorder:
    name: str = "TASCAM X8"
    label: str = "X8"               # volume label the recorder gives its card
    uuid: str = ""                  # filesystem UUID; matched first if set (changes when the card is formatted)
    card_subdir: str = "SOUND"      # folder(s) on the card holding recordings, comma-separated ("" = whole card)
    # Where imports land inside the primary recording folder. {year} comes from the file name
    # (261121_0002 -> 2026, 2026-11-21_... -> 2026) or, failing that, the file's date. {recorder} = name.
    dest_subdir: str = "{year}"
    keep_card_folders: bool = False  # recreate the card's subfolders under dest_subdir
    exclude: list[str] = field(default_factory=lambda: ["UTILITY/*", "SOUNDPAD/*"])
    auto_import: bool = True
    profile: str = ""               # tascam / zoom / sony / olympus (see profiles.py); "" = plain card
    rename_undated: bool = True     # ZOOM0001.WAV -> 261121-143000_ZOOM0001.WAV so card counters never collide
    auto_mount: bool = True         # mount the card ourselves if the desktop doesn't (e.g. COSMIC)
    unmount_after: bool = True
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "Recorder":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Mount:
    target: Path
    source: str
    uuid: str
    label: str
    fstype: str


def _unescape_mount(s: str) -> str:
    """mountinfo escapes space, tab, newline and backslash as octal (\\040 etc.)."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), s)


def _disk_links(kind: str) -> dict[str, str]:
    """/dev/disk/by-label or by-uuid as {real device path: name}."""
    out = {}
    base = Path("/dev/disk") / kind
    try:
        for link in base.iterdir():
            name = link.name.encode().decode("unicode_escape")   # udev writes "My\x20Card"
            out[os.path.realpath(link)] = name
    except OSError:
        pass
    return out


def _removable_target(t: str) -> bool:
    return t.startswith("/media/") or t.startswith("/run/media/")


def list_mounts(mountinfo: str | None = None, labels: dict | None = None, uuids: dict | None = None,
                use_findmnt: bool = True) -> list[Mount]:
    """Removable-looking mounts (under /media or /run/media), read straight from the kernel."""
    labels = _disk_links("by-label") if labels is None else labels
    uuids = _disk_links("by-uuid") if uuids is None else uuids
    mounts: dict[str, Mount] = {}
    if mountinfo is None:
        try:
            mountinfo = Path("/proc/self/mountinfo").read_text()
        except OSError:
            mountinfo = ""
    lines = mountinfo.splitlines()
    for line in lines:
        pre, _, post = line.partition(" - ")
        f, g = pre.split(), post.split()
        if len(f) < 5 or len(g) < 2:
            continue
        target = _unescape_mount(f[4])
        if not _removable_target(target):
            continue
        fstype, source = g[0], _unescape_mount(g[1])
        real = os.path.realpath(source) if source.startswith("/dev/") else source
        mounts[target] = Mount(Path(target), source, uuids.get(real, ""), labels.get(real, ""), fstype)
    # findmnt fills in labels/UUIDs udev didn't publish (and covers kernels without /proc access)
    if not use_findmnt:
        return sorted(mounts.values(), key=lambda m: str(m.target))
    try:
        out = subprocess.run(["findmnt", "-J", "-l", "-o", "TARGET,SOURCE,UUID,LABEL,FSTYPE"],
                             capture_output=True, text=True, timeout=10).stdout
        for r in json.loads(out).get("filesystems", []):
            t = r.get("target") or ""
            if not _removable_target(t):
                continue
            m = mounts.get(t) or Mount(Path(t), r.get("source") or "", "", "", r.get("fstype") or "")
            m.uuid = m.uuid or r.get("uuid") or ""
            m.label = m.label or r.get("label") or ""
            mounts[t] = m
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError):
        pass
    return sorted(mounts.values(), key=lambda m: str(m.target))


def recorder_for_card(mount: Mount, profile: "profiles.Profile") -> Recorder:
    """A new Recorder entry for a recognised card."""
    label = mount.label or mount.target.name
    folders = profiles.folders_for(profile, mount.target)
    return Recorder(name=f"{profile.name.split(' /')[0].split(' recorder')[0]} ({label})", label=label,
                    uuid=mount.uuid, card_subdir=",".join(folders), dest_subdir="{year}",
                    exclude=list(profile.exclude), profile=profile.id)


def unclaimed(cfg: Config, mounts: list[Mount] | None = None) -> list[tuple[Mount, "profiles.Profile"]]:
    """Removable volumes no configured recorder matches but that look like a recorder's card."""
    mounts = list_mounts() if mounts is None else mounts
    claimed = {str(m.target) for m in (match(r, mounts) for r in recorders(cfg)) if m is not None}
    lib = [Config.expand(d) for d in cfg.audio_dirs + cfg.transcript_dirs]
    ignored = {x.lower() for x in cfg.ignored_cards}
    out = []
    for m in mounts:
        if str(m.target) in claimed or not m.target.is_dir():
            continue
        if (m.uuid and m.uuid.lower() in ignored) or (m.label and m.label.lower() in ignored):
            continue
        # never treat a drive that holds the library itself as a recorder card
        if any(str(d).startswith(str(m.target) + os.sep) or d == m.target for d in lib):
            continue
        p = profiles.identify(m.target, m.label)
        if p is not None:
            out.append((m, p))
    return out


def recorders(cfg: Config) -> list[Recorder]:
    return [Recorder.from_dict(d) for d in cfg.recorders]


def match(rec: Recorder, mounts: list[Mount]) -> Mount | None:
    if not rec.enabled:
        return None
    if rec.uuid:
        for m in mounts:
            if m.uuid and m.uuid.lower() == rec.uuid.lower():
                return m
    if rec.label:
        for m in mounts:
            # udisks names the mount folder after the label, so the folder name is a fallback
            if m.label == rec.label or m.target.name == rec.label:
                return m
    return None


def connected(cfg: Config, mounts: list[Mount] | None = None) -> list[tuple[Recorder, Mount]]:
    mounts = list_mounts() if mounts is None else mounts
    out = []
    for r in recorders(cfg):
        m = match(r, mounts)
        if m:
            out.append((r, m))
    return out


# ------------------------------------------------------------------ ledger

def _load_ledger() -> dict:
    try:
        return json.loads(LEDGER.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _save_ledger(d: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, LEDGER)


def _key(rel: PurePosixPath, st: os.stat_result) -> str:
    return f"{rel.as_posix()}|{st.st_size}|{int(st.st_mtime)}"


def year_of(name: str, mtime: float) -> str:
    m = re.match(r"^(\d{2})(\d{2})(\d{2})[_ ]", name)
    if m and 1 <= int(m.group(2)) <= 12:
        return f"20{m.group(1)}"
    m = re.match(r"^((?:19|20)\d{2})-\d{2}-\d{2}", name)
    if m:
        return m.group(1)
    return time.strftime("%Y", time.localtime(mtime))


def dest_rel(rec: Recorder, rel: PurePosixPath, st: os.stat_result,
             take_time: float | None = None) -> PurePosixPath:
    """Where a card file lands in the library. Undated counter names get the take's date prefixed."""
    name = profiles.dated_name(rel.name, take_time or st.st_mtime) if rec.rename_undated else rel.name
    sub = rec.dest_subdir.replace("{year}", year_of(name, st.st_mtime)).replace("{recorder}", rec.name)
    base = PurePosixPath(sub.strip("/")) if sub.strip("/") else PurePosixPath()
    return base / (rel.parent / name if rec.keep_card_folders else name)


def card_roots(rec: Recorder, mount: Mount) -> list[Path]:
    """The folders on the card to read recordings from (falls back to the whole card)."""
    roots = []
    for sub in [x.strip() for x in rec.card_subdir.split(",")] or [""]:
        if not sub:
            return [mount.target]
        hit = profiles.ci_path(mount.target, sub)
        if hit is not None and hit.is_dir():
            roots.append(hit)
    return roots or [mount.target]


def library_index(cfg: Config) -> set[tuple[str, int]]:
    """(lowercased file name, size) for every recording already in any connected recording folder."""
    out = set()
    exts = {e.lower() for e in AUDIO_EXTS}
    for root in cfg.audio_roots():
        for rel, st in walk_files(root):
            if rel.suffix.lower() in exts:
                out.add((rel.name.lower(), st.st_size))
    return out


def pending(rec: Recorder, mount: Mount, cfg: Config | None = None) -> list[tuple[Path, PurePosixPath, os.stat_result]]:
    """Recordings on the card that aren't in the ledger and (if cfg given) aren't already in the library
    under the same name and size, wherever they were filed."""
    roots = card_roots(rec, mount)
    seen = set(_load_ledger().get(rec.name, []))
    have = library_index(cfg) if cfg is not None else set()
    exts = {e.lower() for e in AUDIO_EXTS}
    found = []
    for root in roots:
        for rel, st in walk_files(root):
            if rel.suffix.lower() not in exts:
                continue
            on_card = (root / rel).relative_to(mount.target).as_posix()
            if any(fnmatch.fnmatch(rel.as_posix(), pat) or fnmatch.fnmatch(on_card, pat) for pat in rec.exclude):
                continue
            found.append((root / rel, rel, st))
    times = profiles.take_times([(rel, st.st_mtime) for _, rel, st in found])
    out = []
    for src, rel, st in found:
        if _key(rel, st) in seen:
            continue
        t = times.get((rel.parent.as_posix(), profiles.take_of(rel.stem)[0].lower()))
        lib_name = dest_rel(rec, rel, st, t).name.lower()
        if (rel.name.lower(), st.st_size) in have or (lib_name, st.st_size) in have:
            continue
        out.append((src, rel, st))
    return out


def import_recorder(cfg: Config, rec: Recorder, mount: Mount, log: Callable[[str], None],
                    progress: Callable[[int, int, str], None] | None = None,
                    cancel: threading.Event | None = None) -> list[PurePosixPath]:
    """Copy new recordings into the primary recording folder. Returns their paths relative to the audio roots."""
    roots = cfg.audio_roots()
    if not roots:
        raise RuntimeError("No recording folder is connected to import into.")
    dest_root = roots[0]
    items = pending(rec, mount, cfg)
    times = profiles.take_times([(rel, st.st_mtime) for _, rel, st in items])
    total = sum(st.st_size for _, _, st in items)
    free = shutil.disk_usage(dest_root).free
    if total > free:
        raise RuntimeError(f"{dest_root} has {free / 1e9:.1f} GB free; {total / 1e9:.1f} GB needed.")
    ledger = _load_ledger()
    seen = ledger.setdefault(rec.name, [])
    imported: list[PurePosixPath] = []
    done = 0
    for src, rel, st in items:
        if cancel is not None and cancel.is_set():
            break
        target = dest_rel(rec, rel, st, times.get((rel.parent.as_posix(), profiles.take_of(rel.stem)[0].lower())))
        dst = dest_root / target
        if dst.exists() and dst.stat().st_size == st.st_size:
            log(f"already have {target}")
        else:
            if dst.exists():
                dst = unique_dest(dst)   # same name, different recording (file counter was reset)
            def on_bytes(n, _rel=rel):
                nonlocal done
                done += n
                if progress:
                    progress(done, total, f"{rec.name}: {_rel}")
            try:
                copy_file(src, dst, cancel, on_bytes)
            except InterruptedError:
                break
            log(f"imported {rel} → {dst.relative_to(dest_root)}")
        imported.append(PurePosixPath(dst.relative_to(dest_root).as_posix()))
        seen.append(_key(rel, st))
        _save_ledger(ledger)           # after every file, so a yanked cable loses nothing
    return imported


# Devices we've already tried to mount, or deliberately unmounted. They aren't mounted again until
# they go away and come back (recorder switched out of card reader mode, or unplugged).
_no_automount: set[str] = set()


def _mounted_sources(mountinfo: str) -> set[str]:
    out = set()
    for line in mountinfo.splitlines():
        post = line.partition(" - ")[2].split()
        if len(post) >= 2 and post[1].startswith("/dev/"):
            out.add(os.path.realpath(_unescape_mount(post[1])))
    return out


def unmounted_devices(rec: Recorder, mountinfo: str | None = None, labels: dict | None = None,
                      uuids: dict | None = None) -> list[str]:
    """Block devices that carry this recorder's label/UUID but aren't mounted anywhere."""
    labels = _disk_links("by-label") if labels is None else labels
    uuids = _disk_links("by-uuid") if uuids is None else uuids
    if mountinfo is None:
        try:
            mountinfo = Path("/proc/self/mountinfo").read_text()
        except OSError:
            return []
    mounted = _mounted_sources(mountinfo)
    devs = set()
    if rec.uuid:
        devs |= {d for d, u in uuids.items() if u.lower() == rec.uuid.lower()}
    if rec.label:
        devs |= {d for d, l in labels.items() if l == rec.label}
    return sorted(d for d in devs if d not in mounted)


def _drive_label(path: Path) -> str | None:
    """'/media/me/TOSHIBA EXT/Recordings' -> 'TOSHIBA EXT' (where udisks mounts a drive by its label)."""
    parts = path.parts
    user = os.environ.get("USER") or Path.home().name
    for base in (("/", "media", user), ("/", "run", "media", user)):
        if parts[:len(base)] == base and len(parts) > len(base):
            return parts[len(base)]
    if parts[:2] == ("/", "media") and len(parts) > 2:   # Debian-style /media/<label>
        return parts[2]
    return None


def library_drive_devices(cfg: Config, mountinfo: str | None = None,
                          labels: dict | None = None) -> list[tuple[str, str]]:
    """Plugged-in but unmounted drives that a configured recording/transcript folder lives on."""
    labels = _disk_links("by-label") if labels is None else labels
    if mountinfo is None:
        try:
            mountinfo = Path("/proc/self/mountinfo").read_text()
        except OSError:
            return []
    mounted = _mounted_sources(mountinfo)
    want = set()
    for d in cfg.audio_dirs + cfg.transcript_dirs:
        p = Config.expand(d)
        if not p.is_dir():
            lab = _drive_label(p)
            if lab:
                want.add(lab)
    return [(dev, lab) for dev, lab in labels.items() if lab in want and dev not in mounted]


def automount(cfg: Config, log: Callable[[str], None]) -> list[str]:
    """Mount connected-but-unmounted recorder cards and library drives through udisks (no root needed).
    Returns the devices mounted."""
    for dev in list(_no_automount):
        if not os.path.exists(dev):
            _no_automount.discard(dev)
    if not shutil.which("udisksctl"):
        return []
    done = []
    todo: list[tuple[str, str]] = []
    for rec in recorders(cfg):
        if rec.enabled and rec.auto_mount:
            todo += [(dev, rec.name) for dev in unmounted_devices(rec)]
    if cfg.mount_library_drives:
        todo += library_drive_devices(cfg)
    if cfg.mount_new_cards:
        # cards nobody has set up yet, but whose label says "recorder" (X8, H6_SD, DR-05X, ...)
        ignored = {x.lower() for x in cfg.ignored_cards}
        try:
            mi = Path("/proc/self/mountinfo").read_text()
        except OSError:
            mi = ""
        mounted = _mounted_sources(mi)
        for dev, label in _disk_links("by-label").items():
            if dev not in mounted and profiles.looks_like_recorder_label(label) and label.lower() not in ignored:
                todo.append((dev, label))
    for dev, who in dict(todo).items():
        if dev in _no_automount:
            continue
        _no_automount.add(dev)          # one attempt per appearance
        r = subprocess.run(["udisksctl", "mount", "-b", dev, "--no-user-interaction"],
                           capture_output=True, text=True, timeout=60)
        if r.returncode == 0:
            log(f"{who}: {r.stdout.strip() or 'mounted ' + dev}")
            done.append(dev)
        else:
            log(f"{who}: could not mount {dev}: {r.stderr.strip() or r.stdout.strip()}")
    return done


def unmount(mount: Mount, log: Callable[[str], None]) -> bool:
    if not shutil.which("udisksctl") or not mount.source.startswith("/dev/"):
        log("udisksctl not available; unmount the card yourself before switching the recorder back.")
        return False
    subprocess.run(["sync"], timeout=120)
    r = subprocess.run(["udisksctl", "unmount", "-b", mount.source], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        log(f"Could not unmount {mount.target}: {r.stderr.strip()}")
        return False
    _no_automount.add(os.path.realpath(mount.source))   # don't remount it while it's still plugged in
    log(f"Unmounted {mount.target}. Safe to switch the recorder out of card reader mode.")
    return True


# ------------------------------------------------------------------ cross-process lock (GUI vs `rambler watch`)

@contextmanager
def pipeline_lock():
    """Yields True if this process got the lock, False if another Rambler is mid-run."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    f = open(LOCK, "w")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    finally:
        f.close()
