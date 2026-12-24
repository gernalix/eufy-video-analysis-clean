"""Temporary metadata only. Never open a camera, recording or live inventory."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import private_catalog as c


class CatalogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.root = self.home / "analysis-root"
        self.videos = self.home / "sample"
        self.root.mkdir(mode=0o700)
        self.videos.mkdir(mode=0o700)
        self.address = "rtsp://example.invalid:554/live0"
        self.config = {"cutoff": "20000101T010000Z", "fixed_cutoff": "20000102T010000Z"}
        self.name = "20000101T020000Z-abcdef01-00001.mkv"
        self.rows = {self.name: [1, 2**63 + 1, 33, 1000000001]}
        self.events = [{"at": 1.5, "kind": "rtsp_error", "detail": ["private sample"]}]

    def create(self):
        return c.initialize(self.root, self.address, self.videos, self.config, self.rows, self.events)

    def test_preserve_private_inputs_and_reopen(self):
        self.assertEqual(self.create(), "created")
        self.assertEqual(self.create(), "unchanged")
        self.assertEqual(c.configured(self.root)[1], str(self.videos))
        self.assertEqual((self.root / c.DATABASE).stat().st_mode & 0o777, 0o600)
        backup, = (self.root / "backups").glob("*.sqlite")
        self.assertEqual(backup.stat().st_mode & 0o777, 0o600)
        with closing(c.connect(self.root)) as db:
            self.assertNotIn("private sample", "".join(db.iterdump()))
            self.assertEqual(db.execute("SELECT inode FROM segments").fetchone()[0], str(2**63 + 1))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events").fetchone()[0], 1)
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM cameras")

    def test_no_secret_bearing_endpoints(self):
        for value in ("rtsp://example.invalid/live?token=sample", "rtsp://demo" + "@" + "example.invalid/live",
                      "rtsp://example.invalid/not-a-stream", "rtsp://example.invalid/live\n",
                      "rtsp://example.invalid/live#tag", "http://example.invalid/"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                c.endpoint(value)

    def test_refresh_matches_retention_and_rolls_back_invalid_snapshot(self):
        self.create()
        with self.assertRaises(ValueError):
            c.refresh(self.root, self.videos, {}, [{"at": 1, "kind": "raw message"}])
        with self.assertRaises(ValueError):
            c.refresh(self.root, self.videos, {"../camera": [1, 2, 3, 4]}, [])
        with self.assertRaises(ValueError):
            c.refresh(self.root, self.root, {}, [])
        with closing(c.connect(self.root)) as db:
            self.assertEqual(db.execute("SELECT name FROM segments").fetchall(), [(self.name,)])
        c.refresh(self.root, self.videos, {}, [])
        with closing(c.connect(self.root)) as db:
            self.assertFalse(db.execute("SELECT 1 FROM segments").fetchall())
            self.assertFalse(db.execute("SELECT 1 FROM events").fetchall())
            self.assertEqual(c.validate(db)[0], self.address)

    def test_backup_required_for_settings(self):
        self.create()
        args = (self.root, "rtsp://example.invalid/live1", self.videos, self.config, {}, [])
        with self.assertRaises(ValueError):
            c.initialize(*args)
        with patch.object(c, "backup", side_effect=OSError):
            with self.assertRaises(OSError):
                c.initialize(*args, update=True)
        self.assertEqual(c.configured(self.root)[0], self.address)
        self.assertEqual(c.initialize(*args, update=True), "updated")
        self.assertEqual(len(list((self.root / "backups").glob("*.sqlite"))), 2)
        with closing(c.connect(self.root)) as db:
            self.assertEqual(db.execute("SELECT name FROM segments").fetchall(), [(self.name,)])

    def test_database_never_in_git_or_through_links(self):
        (self.root / ".git").touch()
        with self.assertRaises(ValueError):
            self.create()
        (self.root / ".git").unlink()
        (self.root / c.DATABASE).symlink_to(self.home / "missing")
        with self.assertRaises(ValueError):
            self.create()

    def test_real_cli_with_synthetic_metadata_no_media(self):
        source = self.home / ".config/eufy-video-analysis"
        source.mkdir(mode=0o700, parents=True)
        output = self.root / "analysis"
        output.mkdir(mode=0o700)
        for file, value in ((source / "camera-url", self.address),
                            (self.root / "analysis-config.json", json.dumps(self.config)),
                            (output / "continuity.json", json.dumps({"status": "ok", "events": self.events})),
                            (output / "continuity-cache.json", json.dumps({"version": 1, "observed": self.rows}))):
            file.touch(mode=0o600)
            file.write_text(value)
        result = subprocess.run([sys.executable, "-IB", str(SRC / "private_catalog.py"), "--videos", str(self.videos)],
                                env={"HOME": str(self.home), "EUFY_ANALYSIS_ROOT": str(self.root)},
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "Catalog created")
        self.assertEqual(result.stderr, "")
        self.assertFalse(list(self.videos.iterdir()))
