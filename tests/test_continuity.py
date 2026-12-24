"""Synthetic archive and ffprobe contracts; no camera or private recordings."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import continuity as c


NOW = 1_800_000_000
A = "20270115T080000Z-aaaaaaaa"
B = "20270115T090000Z-bbbbbbbb"


def name(index, session=A):
    return f"{session}-{index:05d}.mkv"


def header(start, end):
    return {"status": "ok", "start": start, "end": end, "duration": end - start}


def signature(epoch):
    return [1, 1, 100, int(epoch * 1e9)]


class ContinuityTests(unittest.TestCase):
    def test_quiet_files_and_open_descriptor(self):
        files = {name(0): signature(NOW - 300), name(1): signature(NOW - 30),
                 name(2): signature(NOW - 10)}
        self.assertEqual(c.finalized(files, NOW, {name(1)}), [name(0)])
        self.assertEqual(c.finalized(files, NOW, None), [name(0), name(1)])
        self.assertEqual(c.finalized({name(0): files[name(0)]}, NOW, None), [])

    def test_wall_clock_coverage_union_and_correlated_restart(self):
        names = [name(0), name(1), name(0, B), name(1, B)]
        files = dict(zip(names, map(signature, (NOW-500, NOW-400, NOW-280, NOW-230))))
        entries = {
            names[0]: {"header": header(1000, 1100), "packet": {
                "status": "ok", "spans": [[1000, 1040], [1046, 1100]]}},
            names[1]: {"header": header(1100, 1200)},
            names[2]: {"header": header(0, 100)},
            names[3]: {"header": header(40, 100)},
        }
        events = [{"kind": "rtsp_error", "at": NOW-393}, {"kind": "retention", "at": NOW-391}]
        report = c.summarize(names, files, entries, NOW, events)
        self.assertEqual(report["recorded_s"], 344)
        self.assertEqual(report["packet_s"], 94)
        self.assertEqual(report["gap_s"], 26)
        self.assertEqual(report["overlap_s"], 10)
        self.assertEqual(report["overlap_count"], 1)
        self.assertEqual(report["unknown_s"], c.WINDOW - 370)
        self.assertEqual([x["basis"] for x in report["gaps"]], ["packet_timestamps", "between_segments"])
        self.assertEqual(report["gaps"][1]["events"], events[:1])
        self.assertEqual(report["latest_header"], "ok")

    def test_missing_ordinal_and_bad_header_remain_unknown(self):
        names = [name(10), name(12), name(13), name(0, B)]
        files = dict(zip(names, map(signature, (NOW-500, NOW-400, NOW-350, NOW-200))))
        entries = {
            names[0]: {"header": header(1000, 1050)},
            names[1]: {"header": header(1100, 1150)},
            names[2]: {"header": {"status": "invalid_container"}},
            names[3]: {"header": header(0, 50)},
        }
        report = c.summarize(names, files, entries, NOW)
        self.assertEqual((report["invalid"], report["recorded_s"], report["gap_s"]), (1, 150, 0))

    def test_premature_end_is_placed_at_declared_time(self):
        names = [name(0), name(1)]
        files = dict(zip(names, map(signature, (NOW-140, NOW-40))))
        entries = {
            names[0]: {"header": header(700, 800),
                       "packet": {"status": "short_packets", "spans": [[700, 775]]}},
            names[1]: {"header": header(800, 900)},
        }
        report = c.summarize(names, files, entries, NOW)
        self.assertEqual(report["packet_coverage"], [[NOW - 240, NOW - 165]])
        self.assertEqual(report["gap_s"], 25)
        self.assertEqual(report["short"], 1)

    def test_probe_parser_nonzero_timestamps_and_demux_errors(self):
        stdout = json.dumps({"streams": [{"codec_type": "video", "start_time": "17.10"}],
                             "format": {"start_time": "17.00", "duration": "4.00"}})
        with patch.object(c, "ffprobe", return_value=subprocess.CompletedProcess([], 0, stdout, "")):
            metadata = c.container(Path("synthetic.mkv"))
        self.assertEqual(metadata, {"status": "ok", "start": 17.1, "end": 21, "duration": 4})
        result = subprocess.CompletedProcess([], 0, "20.8,0.2,K__\n17.1,0.1,___\n", "")
        with patch.object(c, "ffprobe", return_value=result):
            packets = c.packets(Path("synthetic.mkv"), metadata)
        self.assertEqual(packets["status"], "ok")
        for (start, end), (expected_start, expected_end) in zip(
            packets["spans"], [(17.1, 17.2), (20.8, 21)], strict=True,
        ):
            self.assertAlmostEqual(start, expected_start)
            self.assertAlmostEqual(end, expected_end)
        result.stderr = "File ended prematurely"
        with patch.object(c, "ffprobe", return_value=result):
            self.assertEqual(c.packets(Path("synthetic.mkv"), metadata)["status"], "invalid_packets")

    def test_real_synthetic_mkv_and_replaced_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / name(0)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x64:r=10:d=2",
                 "-c:v", "ffv1", "-threads", "1", str(file)],
                check=True, timeout=15,
            )
            sig = c.file_signature(file)
            metadata = c.safe_probe(c.container, file, sig)
            self.assertEqual(metadata, header(0, 2))
            self.assertEqual(c.safe_probe(c.packets, file, sig, metadata),
                             {"status": "ok", "spans": [[0, 2]]})
            file.write_bytes(b"synthetic invalid file")
            self.assertIsNone(c.safe_probe(c.container, file, sig))
            self.assertEqual(c.container(file)["status"], "invalid_container")

    def test_cache_retention_and_active_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, t in enumerate((NOW - 600, NOW - 300, NOW - 25)):
                path = root / name(i)
                path.write_bytes(b"fixture")
                os.utime(path, (t, t))
            (root / name(3)).symlink_to(root / name(1))
            with (patch.object(c.time, "time", return_value=NOW),
                  patch.object(c, "active_recordings", return_value={name(2)}),
                  patch.object(c, "journal", return_value=("sampled", [])),
                  patch.object(c, "resource_budget", return_value=(24, 0)),
                  patch.object(c, "container", return_value=header(0, 300)) as probe):
                one = c.audit(root, root)
                (root / name(0)).unlink()
                two = c.audit(root, root)
                self.assertEqual(probe.call_count, 2)
            self.assertEqual((one["retained"], one["finalized"], one["header"]), (3, 2, 2))
            self.assertEqual((two["header"], two["prefix_disappeared"], two["gap_s"]), (1, 1, 0))
            self.assertEqual(two["retention_deletions"], 0)
            self.assertEqual((root / "continuity.json").stat().st_mode & 0o777, 0o600)
            page = c.page(two)
            self.assertIn("Metadati del contenitore", page)
            self.assertIn("Rilevazione scaduta", page)
            self.assertIn("Kuma rileva scritture recenti", page)
            self.assertNotIn(".mkv", page)

    def test_journal_only_keeps_fixed_categories(self):
        rows = [
            {"__REALTIME_TIMESTAMP": str(NOW * 10**6), "_SYSTEMD_UNIT": c.UNITS[0],
             "MESSAGE": "GStreamer pipeline error at camera: category=read rtsp_status=404 reason=not-found"},
            {"__REALTIME_TIMESTAMP": str(NOW * 10**6), "UNIT": c.UNITS[1],
             "MESSAGE": "Started Access Point with private configuration"},
        ]
        output = "\n".join(map(json.dumps, rows))
        with patch.object(c.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output, "")):
            status, events = c.journal(NOW)
        self.assertEqual(status, "sampled")
        self.assertEqual(events[0]["detail"], ["read", "404", "not-found"])
        self.assertEqual(events[1], {"kind": "access_point_event", "at": NOW, "detail": ["started"]})


    def test_journal_attributes_only_known_recorder_credential_failures(self):
        message = "Credenziale non caricata: Recupero credenziale da Bitwarden fallito."
        row = {"__REALTIME_TIMESTAMP": str(NOW * 10**6), "_SYSTEMD_UNIT": c.UNITS[0]}
        rows = [
            {**row, "MESSAGE": message},
            {**row, "MESSAGE": "Credenziale non caricata: Accesso 1Password fallito."},
            {**row, "MESSAGE": "Credenziale non caricata: Lettore 1Password non raggiungibile."},
            {**row, "MESSAGE": "Credenziale non caricata: Rete non disponibile per 1Password."},
            {**row, "MESSAGE": "Credenziale non caricata: Accesso 1Password fallito. private"},
            {**row, "MESSAGE": message + " synthetic private diagnostic"},
            {**row, "_SYSTEMD_UNIT": c.UNITS[1], "MESSAGE": message},
        ]
        output = "\n".join(map(json.dumps, rows))
        result = subprocess.CompletedProcess([], 0, output, "")
        with patch.object(c.subprocess, "run", return_value=result) as reader:
            status, events = c.journal(NOW)
        args = reader.call_args.args[0]
        self.assertIn("^Credenziale non caricata: ", args[args.index("--grep") + 1])
        self.assertEqual(status, "sampled")
        self.assertEqual(events, [
            {"at": NOW, "kind": "credential_start_failed", "detail": ["fetch_failed"]},
            {"at": NOW, "kind": "credential_start_failed", "detail": ["fetch_failed"]},
            {"at": NOW, "kind": "credential_start_failed", "detail": ["runtime_unreachable"]},
            {"at": NOW, "kind": "credential_start_failed", "detail": ["connection_unavailable"]},
        ])


if __name__ == "__main__":
    unittest.main()
