"""Measure the local RTSP archive using container and video packet timestamps."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import html
import json
import math
import os
from pathlib import Path
import re
import stat
import statistics
import subprocess
import tempfile
import time

NAME = re.compile(r"(\d{8}T\d{6}Z-[0-9a-f]{8})-(\d{5})\.mkv")
HOUR = 3600
WINDOW = 24 * HOUR
CLOSE_AGE = 20
FRESH_AGE = 450
PACKET_GAP = 1.0
WALL_GAP = 2.0
HEADERS_PER_RUN = 24
PACKETS_PER_RUN = 3
PACKET_BYTES = 192 * 1024**2
CACHE_VERSION = 1
UNITS = ("eufy-rtsp-recorder.service", "eufy-camera-network.service")


def file_signature(path):
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("not a regular recording")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def active_recordings():
    """Return open recorder names when the live recorder FD table is readable."""
    try:
        command = ["systemctl", "show", UNITS[0], "-p", "MainPID", "--value"]
        pid = int(subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=3))
        if pid <= 0:
            return None
        active = set()
        for fd in Path(f"/proc/{pid}/fd").iterdir():
            try:
                active.add(Path(os.readlink(fd)).name)
            except FileNotFoundError:
                continue
        return active
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def inventory(directory):
    files = {}
    with os.scandir(directory) as entries:
        for entry in entries:
            if NAME.fullmatch(entry.name):
                try:
                    files[entry.name] = file_signature(Path(entry.path))
                except (OSError, ValueError):
                    continue
    return files


def finalized(files, now, active):
    if not files:
        return []
    # With no FD visibility, reserve the newest recording in addition to
    # waiting for all other candidates to be quiet.
    newest = max(files, key=lambda name: (files[name][3], name))
    excluded = {newest} if active is None else active
    return sorted(
        (name for name, signature in files.items()
         if name not in excluded and now - signature[3] / 1e9 >= CLOSE_AGE),
        key=lambda name: (files[name][3], name),
    )


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def ffprobe(path, arguments, timeout):
    return subprocess.run(
        ["nice", "-n", "10", "ionice", "-c", "3", "ffprobe", "-v", "error", "-threads", "1",
         *arguments, str(path)],
        capture_output=True, text=True, timeout=timeout, errors="replace",
    )


def container(path):
    result = ffprobe(path, [
        "-select_streams", "v:0", "-show_entries",
        "stream=codec_type,start_time:format=start_time,duration", "-of", "json",
    ], 5)
    if result.returncode or result.stderr:
        return {"status": "invalid_container"}
    value = json.loads(result.stdout)
    stream = next((s for s in value.get("streams", []) if s.get("codec_type") == "video"), None)
    if stream is None:
        return {"status": "no_video"}
    fmt = value.get("format", {})
    start = number(stream.get("start_time"))
    beginning = number(fmt.get("start_time"))
    duration = number(fmt.get("duration"))
    if start is None or beginning is None or duration is None or duration <= 0 or beginning + duration <= start:
        return {"status": "missing_timing"}
    return {"status": "ok", "start": start, "end": beginning + duration, "duration": duration}


def merge(intervals, tolerance=0):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + tolerance:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def packets(path, header):
    result = ffprobe(path, [
        "-select_streams", "v:0", "-show_packets", "-show_entries",
        "packet=pts_time,duration_time,flags", "-of", "csv=p=0",
    ], 15)
    if result.returncode or result.stderr:
        return {"status": "invalid_packets"}
    parsed = []
    for line in result.stdout.splitlines():
        fields = line.split(",")
        if len(fields) < 3 or "C" in fields[2]:
            return {"status": "invalid_packets"}
        pts, duration = map(number, fields[:2])
        if pts is None:
            return {"status": "missing_packet_timing"}
        parsed.append((pts, duration))
    if not parsed:
        return {"status": "no_packets"}
    durations = [duration for _, duration in parsed if duration and 0 < duration <= PACKET_GAP]
    if not durations:
        return {"status": "missing_packet_timing"}
    nominal = statistics.median(durations)
    spans = merge(
        [(pts, pts + (duration if duration and 0 < duration <= PACKET_GAP else nominal))
         for pts, duration in parsed],
        PACKET_GAP,
    )
    if header["status"] == "ok" and (
        spans[0][0] - header["start"] > WALL_GAP or header["end"] - spans[-1][1] > WALL_GAP
    ):
        return {"status": "short_packets", "spans": spans}
    return {"status": "ok", "spans": spans}


def safe_probe(probe, path, signature, *args):
    try:
        if signature != file_signature(path):
            return None
        result = probe(path, *args)
        if signature == file_signature(path):
            return result
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def resource_budget():
    try:
        with open("/proc/meminfo") as handle:
            available = next(int(line.split()[1]) for line in handle if line.startswith("MemAvailable:"))
        pressure = {}
        for resource in ("cpu", "memory", "io"):
            with open(f"/proc/pressure/{resource}") as handle:
                pressure[resource] = float(handle.readline().split()[1].split("=")[1])
    except (OSError, StopIteration, IndexError, ValueError):
        return 2, 0
    if available < 1024**2 or max(pressure["memory"], pressure["io"]) > 10:
        return 0, 0
    if available < 2 * 1024**2 or pressure["cpu"] > 30 or max(pressure["memory"], pressure["io"]) > 2:
        return 6, int(available >= 2 * 1024**2 and pressure["io"] < 5 and pressure["memory"] < 3)
    return HEADERS_PER_RUN, PACKETS_PER_RUN


def select_samples(names, entries):
    ready = [name for name in names if name in entries and "header" in entries[name]]
    if not ready:
        return []
    ready_set = set(ready)
    edges = [name for left, right in zip(names, names[1:]) if left[:-10] != right[:-10]
             for name in (left, right) if name in ready_set]
    suspect = [name for name in reversed(ready) if entries[name]["header"]["status"] != "ok"]
    selected = [ready[-1], *reversed(edges), *suspect]
    sampled_hours = {entries[name]["sig"][3] // (HOUR * 10**9)
                     for name in ready if "packet" in entries[name]}
    for name in reversed(ready):
        hour = entries[name]["sig"][3] // (HOUR * 10**9)
        if hour not in sampled_hours:
            sampled_hours.add(hour)
            selected.append(name)
    return list(dict.fromkeys(selected))


EVENTS = (
    (re.compile(r"GStreamer pipeline error at [\w-]+: category=([\w-]+) rtsp_status=(\d{1,3}) reason=([\w-]+)$"),
     "rtsp_error"),
    (re.compile(r"RTSP recorder stalled; restarting service$"), "recorder_stalled"),
    (re.compile(r"Scheduled restart job, restart counter is at \d+\.?$"), "recorder_restart"),
    (re.compile(r"Deleted (\d+) expired/over-quota recordings; remaining bytes=\d+$"), "retention"),
    (re.compile(r"Started Eufy RTSP recorder \("), "recorder_start"),
    (re.compile(r"Eufy RTSP pipeline closed$"), "recorder_closed"),
)
CREDENTIAL_FAILURES = {
    "Credenziale non caricata: Accesso 1Password fallito.": "fetch_failed",
    "Credenziale non caricata: Lettore 1Password non raggiungibile.": "runtime_unreachable",
    "Credenziale non caricata: Rete non disponibile per 1Password.": "connection_unavailable",
    "Credenziale non caricata: Risposta 1Password non valida.": "fetch_failed",
    # Keep the fixed categories from historical logs.
    "Credenziale non caricata: Recupero credenziale da Bitwarden fallito.": "fetch_failed",
    "Credenziale non caricata: Runtime Bitwarden non raggiungibile.": "runtime_unreachable",
    "Credenziale non caricata: Connessione Bitwarden non disponibile.": "connection_unavailable",
}
AP_TRANSITION = re.compile(r"^(Starting|Started|Stopping|Stopped|Failed|Finished) ")


def journal(beginning):
    command = ["journalctl", "--quiet", "--no-pager", "-o", "json", "-n", "256",
               "--since", f"@{int(beginning - 60)}", "--output-fields=MESSAGE,_SYSTEMD_UNIT,UNIT",
               "--grep", "pipeline error|recorder stalled|restart counter|expired/over-quota|"
               "Started Eufy RTSP|pipeline closed|^Credenziale non caricata: |"
               "^(Starting|Started|Stopping|Stopped|Failed|Finished) "]
    for unit in UNITS:
        command.extend(["-u", unit])
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5)
        if result.stderr or result.returncode not in (0, 1):
            return "unavailable", []
        events = []
        for line in result.stdout.splitlines():
            row = json.loads(line)
            message = row.get("MESSAGE", "")
            epoch = int(row["__REALTIME_TIMESTAMP"]) / 1e6
            unit = row.get("UNIT") or row.get("_SYSTEMD_UNIT")
            if not isinstance(message, str):
                continue
            if unit == UNITS[1]:
                if row.get("UNIT") == UNITS[1] and (match := AP_TRANSITION.match(message)):
                    events.append({"at": epoch, "kind": "access_point_event",
                                   "detail": [match.group(1).lower()]})
                continue
            if unit == UNITS[0] and (failure := CREDENTIAL_FAILURES.get(message)):
                events.append({"at": epoch, "kind": "credential_start_failed", "detail": [failure]})
                continue
            for pattern, kind in EVENTS:
                if match := pattern.search(message):
                    events.append({"at": epoch, "kind": kind, "detail": list(match.groups())})
                    break
        return ("sampled" if result.stdout else "no_visible_events"), events
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return "unavailable", []


def subtract(intervals, covered):
    """Subtract disjoint coverage from candidate gaps."""
    remaining = []
    for start, end in intervals:
        for a, b in covered:
            if b <= start:
                continue
            if a >= end:
                break
            if a > start:
                remaining.append([start, a])
            start = max(start, b)
            if start >= end:
                break
        if start < end:
            remaining.append([start, end])
    return remaining


def overlaps(intervals):
    end = -math.inf
    repeated = []
    for a, b in sorted(intervals):
        if a < end:
            repeated.append((a, min(b, end)))
        end = max(end, b)
    return merge(repeated)


def seconds(intervals):
    return sum(b - a for a, b in intervals)


def summarize(names, files, entries, now, events=()):
    beginning = now - WINDOW
    estimates, checked, gap_candidates, packet_holes = [], [], [], []
    counts = dict(header=0, packet=0, invalid=0, incomplete=0, short=0)
    previous = None
    last_measured = None

    def clip(a, b):
        return max(a, beginning), min(b, now)

    for name in names:
        entry = entries.get(name, {})
        header = entry.get("header", {})
        packet = entry.get("packet", {})
        spans = packet.get("spans", [])
        written = files[name][3] / 1e9
        counts["header"] += bool(header)
        counts["packet"] += bool(packet)
        counts["invalid"] += (header.get("status") in {"invalid_container", "no_video"}
                              or packet.get("status") in {"invalid_packets", "no_packets"})
        counts["incomplete"] += (header.get("status") == "missing_timing"
                                 or packet.get("status") == "missing_packet_timing")
        counts["short"] += packet.get("status") == "short_packets"
        usable_header = header.get("status") == "ok" and packet.get("status") not in {
            "invalid_packets", "no_packets", "short_packets",
        }
        if usable_header and not spans:
            media_start, media_end = header["start"], header["end"]
        elif spans:
            media_start, media_end = spans[0][0], spans[-1][1]
        else:
            previous = None
            continue
        # A shortened read is positioned using the declared end. Anchoring
        # the last surviving packet to mtime would shift it into the hole.
        media_anchor = header["end"] if usable_header or packet.get("status") == "short_packets" else media_end
        wall = written - media_anchor
        start, end = wall + media_start, wall + media_end
        estimates.extend(clip(wall+a, wall+b) for a, b in (spans or [(media_start, media_end)]))
        checked.extend(clip(wall+a, wall+b) for a, b in spans)
        packet_holes.extend(clip(wall+b, wall+c) for (_, b), (c, _) in zip(spans, spans[1:]))
        last_measured = max(last_measured or end, end)
        session, index = NAME.fullmatch(name).groups()
        if previous:
            prev_session, prev_index, prev_media_end, prev_wall_end, prev_short = previous
            # A missing ordinal can also mean a segment was removed. File
            # mtimes across session restarts are estimates of wall time.
            adjacent = (prev_session == session and int(index) == prev_index + 1
                        and (media_start - prev_media_end > WALL_GAP or prev_short))
            restarted = prev_session != session and int(index) == 0
            if (adjacent or restarted) and start - prev_wall_end > WALL_GAP:
                gap_candidates.append(clip(prev_wall_end, start))
        previous = session, int(index), media_end, end, packet.get("status") == "short_packets"

    union = merge(estimates)
    packet_union = merge(checked)
    inter = [x for x in subtract(merge(gap_candidates), union) if x[1] - x[0] > WALL_GAP]
    inner = [x for x in subtract(merge(packet_holes), union) if x[1] - x[0] > PACKET_GAP]
    gaps = [
        {"start": a, "end": b, "basis": basis,
         "events": [event for event in events
                    if event["kind"] != "retention" and a - 15 <= event["at"] <= b + 15]}
        for basis, intervals in (("between_segments", inter), ("packet_timestamps", inner))
        for a, b in intervals
    ]
    gap_union = merge([*inter, *inner])
    duplicates = [x for x in overlaps(estimates) if x[1] - x[0] > WALL_GAP]
    recorded = seconds(union)
    last_closed = files[names[-1]][3] / 1e9 if names else None
    latest = entries.get(names[-1], {}) if names else {}
    return {
        "from": beginning, "to": now, "finalized": len(names), **counts,
        "recorded_s": recorded, "packet_s": seconds(packet_union), "gap_s": seconds(gap_union),
        "overlap_s": seconds(duplicates), "overlap_count": len(duplicates),
        "unknown_s": max(0, WINDOW - recorded - seconds(gap_union)),
        "last_closed": last_closed, "last_measured": last_measured,
        "latest_header": latest.get("header", {}).get("status"),
        "latest_packet": latest.get("packet", {}).get("status"),
        "gaps": sorted(gaps, key=lambda x: x["start"]),
        "coverage": union, "packet_coverage": packet_union, "overlaps": duplicates,
    }


def read_cache(path):
    try:
        data = json.loads(path.read_text())
        if data.get("version") == CACHE_VERSION:
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return {}


def atomic(path, content):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic(path, json.dumps(data, allow_nan=False, separators=(",", ":")))


def audit(directory, output):
    now = time.time()
    active = active_recordings()
    try:
        files = inventory(directory)
    except OSError:
        report = {"status": "unavailable", "to": now}
        write_json(output / "continuity.json", report)
        return report
    names = [name for name in finalized(files, now, active)
             if files[name][3] / 1e9 >= now - WINDOW]
    cached = read_cache(output / "continuity-cache.json")
    entries = {name: entry for name in names if (entry := cached.get("entries", {}).get(name))
               and entry.get("sig") == files[name]}
    oldest = min((signature[3] / 1e9 for signature in files.values()), default=None)
    removed = [signature[3] / 1e9 for name, signature in cached.get("observed", {}).items()
               if name not in files]
    # The recorder prunes oldest first, but the historical journal contains
    # aggregate deletion counts only. Keep disappearance and policy evidence separate.
    removals = [item for item in cached.get("removals", []) if item[0] >= now - WINDOW]
    removals.extend((now, epoch, oldest is not None and epoch < oldest) for epoch in removed)
    header_limit, packet_limit = resource_budget()
    priority = names[-1:] + names[:-1]
    pending = [name for name in priority
               if "header" not in entries.get(name, {}) and entries.get(name, {}).get("retry_at", 0) <= now]
    for name in pending[:header_limit]:
        result = safe_probe(container, directory / name, files[name])
        entries[name] = {"sig": files[name], **({"header": result} if result else {"retry_at": now + 600})}

    used_bytes = attempts = 0
    for name in select_samples(names, entries):
        if attempts >= packet_limit:
            break
        entry = entries[name]
        size = files[name][2]
        if "packet" in entry or entry.get("packet_retry_at", 0) > now or used_bytes + size > PACKET_BYTES:
            continue
        used_bytes += size
        attempts += 1
        result = safe_probe(packets, directory / name, files[name], entry["header"])
        if result:
            entry["packet"] = result
        else:
            entry["packet_retry_at"] = now + 600

    # Drop files affected by rotation or replacement during the batch, even
    # if their data came from a cache hit.
    unchanged_names = []
    for name in names:
        try:
            unchanged = file_signature(directory / name) == files[name]
        except (OSError, ValueError):
            unchanged = False
        if unchanged:
            unchanged_names.append(name)
        else:
            entries.pop(name, None)
    journal_status, events = journal(now - WINDOW)
    report = summarize(unchanged_names, files, entries, now, events)
    report.update(
        status="ok", finalized_basis="quiet_and_fd" if active is not None else "quiet_skip_newest",
        retained_since=oldest, retained=len(files),
        prefix_disappeared=sum(edge for _, _, edge in removals),
        interior_disappeared=sum(not edge for _, _, edge in removals),
        journal_status=journal_status, events=events,
        retention_deletions=sum(int(event["detail"][0]) for event in events
                               if event["kind"] == "retention" and now - WINDOW <= event["at"] <= now),
        budget={"headers": header_limit, "packets": packet_limit},
    )
    write_json(output / "continuity-cache.json", {
        "version": CACHE_VERSION, "entries": entries, "observed": files, "removals": removals,
    })
    write_json(output / "continuity.json", report)
    return report


def timeline(report):
    start = report["from"]
    packet = report["packet_coverage"]
    layers = (
        ("container", subtract(report["coverage"], packet)),
        ("checked", packet),
        ("gap", merge((item["start"], item["end"]) for item in report["gaps"])),
    )
    bars = []
    for kind, intervals in layers:
        for a, b in intervals:
            left = (a - start) / WINDOW * 100
            width = (b - a) / WINDOW * 100
            bars.append(f'<span class="{kind}" style="left:{left:.5f}%;width:{width:.5f}%"></span>')
    return (
        '<div class="coverage-bar" aria-hidden="true">' + "".join(bars) + '</div>'
        '<div class="legend"><span class="key checked">Pacchetti video</span>'
        '<span class="key container">Metadati del contenitore</span>'
        '<span class="key gap">Vuoti osservati</span>'
        '<span class="key unknown">Senza riscontro</span></div>'
    )


def panel(report):
    if not report or report.get("status") != "ok":
        return '<section class="section" id="rtsp"><h1>Continuità RTSP</h1><p class="empty">Archivio da verificare.</p></section>'

    def minutes(value):
        return f"{value / 60:.1f}".replace(".", ",") + " min"

    def local(value):
        return dt.datetime.fromtimestamp(value).astimezone().strftime("%d/%m %H:%M:%S %Z") if value is not None else "—"

    age = report["to"] - report["last_measured"] if report["last_measured"] is not None else None
    if age is None:
        state = "Nessun segmento misurabile"
    elif age > FRESH_AGE:
        state = "Nessuna registrazione misurata negli ultimi 7 minuti e 30 secondi"
    elif report["latest_packet"] == "ok":
        state = "Ultimo segmento verificato sui pacchetti video"
    elif report["latest_packet"] or report["latest_header"] != "ok":
        state = "L’ultimo segmento chiuso è da verificare"
    else:
        state = "Segmento misurato di recente"
    labels = {
        "rtsp_error": "errore RTSP", "recorder_stalled": "scritture ferme",
        "recorder_restart": "riavvio del servizio", "access_point_event": "evento dell’access point",
        "recorder_closed": "chiusura del recorder", "recorder_start": "avvio del recorder",
        "credential_start_failed": "recupero credenziali fallito prima dell’avvio RTSP",
    }
    ap_actions = {"starting": "avvio", "started": "avviato", "stopping": "arresto",
                  "stopped": "arrestato", "failed": "errore", "finished": "avvio completato"}
    details = []
    for gap in report["gaps"]:
        observations = []
        for event in gap["events"]:
            label = labels[event["kind"]]
            if event["kind"] == "rtsp_error":
                category, code, reason = event["detail"]
                label += f" ({category}" + (f", RTSP {code}" if int(code) else "")
                label += (f", {reason}" if reason != "unspecified" else "") + ")"
            elif event["kind"] == "access_point_event":
                label += f" ({ap_actions[event['detail'][0]]})"
            observations.append(label)
        evidence = ", ".join(dict.fromkeys(observations))
        basis = "pacchetti video" if gap["basis"] == "packet_timestamps" else "tra segmenti"
        details.append(
            f'<li>{local(gap["start"])} – {local(gap["end"])} · {gap["end"] - gap["start"]:.1f} s '
            f'· {basis}{(" · " + html.escape(evidence)) if evidence else ""}</li>'
        )
    journal_note = {
        "unavailable": "Journal non leggibile in questa rilevazione.",
        "no_visible_events": "Nessun evento pertinente visibile nel journal.",
        "sampled": "Correlazioni temporali dagli eventi visibili nel journal.",
    }[report["journal_status"]]
    return f"""<section class="section" id="rtsp"><h1>Continuità RTSP</h1><div class="panel">
    <p><strong>{state}</strong> · Ultimo segmento chiuso {local(report["last_closed"])}.
    Rilevazione <time data-epoch="{report["to"]:.0f}">{local(report["to"])}</time>.</p>
    <p>Nelle ultime 24 ore · <strong>{minutes(report["recorded_s"])}</strong> di copertura stimata,
    di cui <strong>{minutes(report["packet_s"])}</strong> riscontrati nei pacchetti video.
    <strong>{minutes(report["gap_s"])}</strong> di vuoti osservati,
    <strong>{minutes(report["overlap_s"])}</strong> di sovrapposizioni oltre 2 s
    e <strong>{minutes(report["unknown_s"])}</strong> senza riscontro.</p>
    <p class="subtle">{local(report["from"])} – {local(report["to"])}</p>
    {timeline(report)}
    <p>Metadati letti per {report["header"]}/{report["finalized"]} segmenti chiusi.
    Pacchetti controllati per {report["packet"]}. Esiti anomali · {report["invalid"]} illeggibili o senza video,
    {report["incomplete"]} con tempi mancanti, {report["short"]} con pacchetti più brevi della durata dichiarata.</p>
    <p class="subtle">Primo file ancora presente, ultima scrittura {local(report["retained_since"])}.
    Rimozioni rilevate dal journal · {report["retention_deletions"]}. {journal_note}
    File prima presenti e ora assenti · {report["prefix_disappeared"]} prima dell’archivio rimasto e
    {report["interior_disappeared"]} al suo interno o in posizione incerta.</p>
    <p class="subtle">Kuma rileva scritture recenti. Gli orari qui sono stime ancorate all’ultima scrittura dei
    file chiusi. Il tratto in corso e gli intervalli incerti rimangono senza riscontro.
    I pacchetti sono letti senza decodifica. Limite per ciclo · {report["budget"]["headers"]} header
    e {report["budget"]["packets"]} letture di pacchetti.</p>
    <details><summary>Vuoti osservati · {len(details)}</summary><ul>{"".join(details) or "<li>Nessun vuoto individuato nei segmenti esaminati.</li>"}</ul></details>
    <p><a href="continuity.json">Misure RTSP JSON</a></p></div></section>"""


def page(report):
    return f"""<!doctype html><html lang="it"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Continuità RTSP · Eufy</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f6f8;color:#17212e;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:900px;margin:auto;padding:24px 18px}}h1{{line-height:1.2}}
a,summary{{color:#175a83}}summary{{cursor:pointer}}.panel,.empty{{background:white;border:1px solid #dce2e8;border-radius:12px;padding:18px}}
.panel p:first-child{{margin-top:0}}.subtle,.legend{{font-size:14px;color:#536172}}
.coverage-bar{{position:relative;height:20px;overflow:hidden;border-radius:4px;background:#dce2e8}}
.coverage-bar span{{position:absolute;height:100%}}.checked{{--swatch:#397a65}}.container{{--swatch:#8db6ce}}
.gap{{--swatch:#d28b44}}.unknown{{--swatch:#dce2e8}}.coverage-bar span,.key::before{{background:var(--swatch)}}
.legend{{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:8px}}
.key::before{{content:"";display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:2px}}
#stale{{color:#795019;font-weight:650}}
</style></head><body><main><nav><a href="report.html">Torna alla revisione Eufy</a></nav>
<p id="stale" hidden>Rilevazione scaduta. Ricarica la pagina per leggere l’ultimo risultato disponibile.</p>
{panel(report)}</main><script>
const timestamp = document.querySelector("time[data-epoch]");
if (timestamp) {{
  const stale = document.getElementById("stale");
  function showAge() {{
    stale.hidden = Date.now() / 1000 - Number(timestamp.dataset.epoch) <= {FRESH_AGE};
  }}
  showAge();
  setInterval(showAge, 30000);
}}
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(os.environ.get("EUFY_ANALYSIS_ROOT", Path.home() / ".local/share/eufy-video-analysis"))
    import runpy
    catalog = runpy.run_path(str(Path(__file__).with_name("private_catalog.py")))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--output", type=Path, default=root / "analysis")
    args = parser.parse_args()
    os.umask(0o077)
    videos = (catalog["external"](args.directory) if args.directory is not None
              else catalog["video_directory"](root))
    catalog["external"](args.output).mkdir(mode=0o700, exist_ok=True)
    try:
        with catalog["locked"](catalog["directory"](args.output)):
            report = audit(videos, args.output)
            if args.output == root / "analysis" and report["status"] == "ok" and args.directory is None:
                cache = read_cache(args.output / "continuity-cache.json")
                catalog["refresh"](root, videos, cache["observed"], report["events"])
            atomic(args.output / "continuity.html", page(report))
    except BlockingIOError:
        return
    print("CONTINUITY", report["status"], report.get("header", 0), "headers",
          report.get("packet", 0), "packet probes", flush=True)


if __name__ == "__main__":
    main()
