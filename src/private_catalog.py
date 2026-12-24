"""Local camera settings, segment signatures and bounded diagnostic categories.

No RTSP transport, media reads or authentication. Import only reviewed local
configuration and the recorder's existing continuity metadata.
"""
from argparse import ArgumentParser
from contextlib import closing, contextmanager
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
from urllib.parse import urlsplit

DATABASE = "private-archive.sqlite"
NAME = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}-\d{5}\.mkv")
KINDS = {"rtsp_error", "recorder_stalled", "recorder_restart", "retention",
         "recorder_start", "recorder_closed", "credential_start_failed", "access_point_event"}
SCHEMA = """
CREATE TABLE cameras (
    slot INTEGER PRIMARY KEY CHECK(slot=1), endpoint TEXT NOT NULL,
    directory TEXT NOT NULL, cutoff TEXT NOT NULL, fixed_cutoff TEXT NOT NULL
);
CREATE TABLE segments (
    name TEXT PRIMARY KEY NOT NULL, device TEXT NOT NULL, inode TEXT NOT NULL,
    bytes INTEGER NOT NULL CHECK(bytes>=0), modified_ns INTEGER NOT NULL
);
CREATE TABLE events (
    ordinal INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL
);
PRAGMA user_version=1;
"""


def external(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("An absolute path is required")
    for p in (path, *path.parents):
        if (p.name in {".git", ".."} or p.is_symlink() or os.path.lexists(p / ".git")
                or ((p / "HEAD").exists() and (p / "objects").is_dir())):
            raise ValueError("Choose a private location outside Git")
    return path


def directory(path):
    path = external(path)
    info = path.lstat()
    if (path in (Path.home(), Path("/")) or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700):
        raise PermissionError("Expected private directory (0700)")
    return path


def private(path):
    path = external(path)
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600):
        raise PermissionError("Expected private file (0600)")
    return path


def endpoint(value):
    # The connection string must contain no user info, token, query or fragment.
    url = urlsplit(value)
    if (not re.fullmatch(r"rtsps?://[A-Za-z0-9.-]+(?::\d{1,5})?/(?:live|stream|channel|ch)?\d{0,3}", value)
            or not url.hostname or url.port == 0):
        raise ValueError("Expected a credential-free camera address")
    return value


def settings(address, videos, cutoff, fixed):
    root = directory(videos)
    if any(c in str(root) for c in ('"', '\n', '\r', '%', '\\')):
        raise ValueError("Unsupported recording path")
    for stamp in (cutoff, fixed):
        if not isinstance(stamp, str) or not re.fullmatch(r"\d{8}T\d{6}Z", stamp):
            raise ValueError("Unexpected cutoff")
        datetime.strptime(stamp, "%Y%m%dT%H%M%SZ")
    return endpoint(address), str(root), cutoff, fixed


def validate(db):
    if (db.execute("PRAGMA user_version").fetchone()[0] != 1
            or db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
            or db.execute("PRAGMA foreign_key_check").fetchone()):
        raise ValueError("Invalid catalog")
    row, = db.execute("SELECT endpoint, directory, cutoff, fixed_cutoff FROM cameras").fetchall()
    return settings(*row)


def connect(root, *, write=False):
    path = private(directory(root) / DATABASE)
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(str(path) + suffix)
        if os.path.lexists(sidecar):
            private(sidecar)
    db = sqlite3.connect(path.as_uri() + ("?mode=rw" if write else "?mode=ro"), uri=True)
    db.execute("PRAGMA trusted_schema = OFF")
    return db


def configured(root):
    with closing(connect(root)) as db:
        return validate(db)


def video_directory(root):
    if "EUFY_VIDEO_DIR" in os.environ:
        return directory(Path(os.environ["EUFY_VIDEO_DIR"]))
    return Path(configured(root)[1])


def analysis_settings(root):
    if "EUFY_VIDEO_DIR" in os.environ and not os.path.lexists(root / DATABASE):
        # Explicit local fixtures and pre-import installations.
        legacy = json.loads(private(directory(root) / "analysis-config.json").read_text())
        return video_directory(root), legacy["cutoff"], legacy["fixed_cutoff"]
    _, videos, cutoff, fixed = configured(root)
    if "EUFY_VIDEO_DIR" in os.environ and video_directory(root) != Path(videos):
        raise ValueError("Configuration and media directory differ")
    return Path(videos), cutoff, fixed


def replace_snapshot(db, observed, events):
    """Match the latest successful continuity window. No free text or report payload."""
    segments = []
    kinds = []
    for name, signature in observed.items():
        if (not NAME.fullmatch(name) or len(signature) != 4
                or any(type(n) is not int or n < 0 for n in signature)):
            raise ValueError("Unrecognized recording signature")
        dev, inode, size, mtime = signature
        segments.append((name, str(dev), str(inode), size, mtime))
    for index, event in enumerate(events):
        when, kind = event["at"], event["kind"]
        if type(when) not in (int, float) or not math.isfinite(when) or when < 0 or kind not in KINDS:
            raise ValueError("Unrecognized continuity event")
        kinds.append((index, when, kind))
    db.execute("DELETE FROM segments")
    db.execute("DELETE FROM events")
    db.executemany("INSERT INTO segments VALUES (?,?,?,?,?)", segments)
    db.executemany("INSERT INTO events VALUES (?,?,?)", kinds)
    compare(db, segments, kinds)


def compare(db, segments, kinds):
    if (db.execute("SELECT * FROM segments ORDER BY name").fetchall() != sorted(segments)
            or db.execute("SELECT * FROM events ORDER BY ordinal").fetchall() != kinds):
        raise ValueError("Snapshot readback failed")


def refresh(root, videos, observed, events):
    """Only update a configured owner database for the matching recording directory."""
    if not os.path.lexists(root / DATABASE):
        return
    with closing(connect(root, write=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if directory(videos) != Path(validate(db)[1]):
            raise ValueError("Different camera source")
        replace_snapshot(db, observed, events)


def snapshot(path, expected):
    with closing(sqlite3.connect(private(path).as_uri() + "?mode=ro", uri=True)) as read:
        if validate(read) != expected:
            raise ValueError("Settings readback failed")
        return list(read.iterdump())


def backup(path, folder, expected):
    folder.mkdir(mode=0o700, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix="before-settings-", suffix=".sqlite", dir=directory(folder))
    os.close(fd)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(filename)) as dest:
            src.backup(dest)
    if snapshot(Path(filename), expected) != snapshot(path, expected):
        raise ValueError("Catalog backup mismatch")


def initialize(root, address, videos, config, observed, events, *, update=False):
    desired = settings(address, videos, config["cutoff"], config["fixed_cutoff"])
    path = directory(root) / DATABASE
    if os.path.lexists(path):
        with closing(connect(root, write=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = validate(db)
            if prior == desired:
                return "unchanged"
            if not update or prior[1] != desired[1]:
                raise ValueError("Review settings before changing a configured camera")
            backup(path, root / "backups", prior)
            db.execute("UPDATE cameras SET endpoint=?, directory=?, cutoff=?, fixed_cutoff=? WHERE slot=1", desired)
            if validate(db) != desired:
                raise ValueError("Settings update failed")
        if configured(root) != desired:
            raise ValueError("Updated configuration not verified")
        return "updated"
    if update or any(os.path.lexists(str(path) + e) for e in ("-wal", "-shm", "-journal")):
        raise ValueError("Missing or incomplete catalog")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / DATABASE
        staged.touch(mode=0o600)
        with closing(sqlite3.connect(staged)) as db, db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO cameras VALUES(1,?,?,?,?)", desired)
            replace_snapshot(db, observed, events)
        baseline = snapshot(staged, desired)
        backup(staged, root / "backups", desired)
        os.link(staged, path)
    if snapshot(path, desired) != baseline:
        raise ValueError("Catalog activation not verified")
    return "created"


@contextmanager
def locked(output):
    lock = external(output / ".continuity.lock")
    if os.path.lexists(lock):
        private(lock)
    fd = os.open(lock, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True, help="Existing dedicated recording directory")
    parser.add_argument("--update-settings", action="store_true")
    args = parser.parse_args()
    root = directory(Path(os.environ.get("EUFY_ANALYSIS_ROOT", Path.home() / ".local/share/eufy-video-analysis")))
    source = directory(Path.home() / ".config/eufy-video-analysis")
    address = private(source / "camera-url").read_text().strip()
    config = json.loads(private(root / "analysis-config.json").read_text())
    output = root / "analysis"
    output.mkdir(mode=0o700, exist_ok=True)
    with locked(directory(output)):
        observed, events = {}, []
        if any(os.path.lexists(output / f) for f in ("continuity-cache.json", "continuity.json")):
            cache = json.loads(private(output / "continuity-cache.json").read_text())
            report = json.loads(private(output / "continuity.json").read_text())
            if report.get("status") != "ok" or cache.get("version") != 1:
                raise ValueError("Review continuity inputs")
            observed, events = cache["observed"], report["events"]
        print("Catalog", initialize(root, address, args.videos, config, observed, events,
                                    update=args.update_settings))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Exception as error:
        raise SystemExit(f"Catalog operation stopped ({type(error).__name__})") from None
