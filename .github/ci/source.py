"""Check the exact committed tree, never echo a finding or its path in public logs."""
from collections import Counter
import re
import subprocess

# Review additions here. A new path, a binary, a submodule or a link fails CI.
FILES = {
    ".github/ci/source.py",
    ".github/ci/tool.py",
    ".github/workflows/checks.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/codeql.yml",
    ".gitignore",
    "README.md",
    "examples/analysis-config.example.json",
    "requirements.txt",
    "src/activity.py",
    "src/behavior.py",
    "src/continuity.py",
    "src/private_catalog.py",
    "src/review.py",
    "tests/test_activity.py",
    "tests/test_continuity.py",
    "tests/test_metrics.py",
    "tests/test_private_catalog.py",
    "tests/test_review.py",
}
SQLITE = (b"SQLite format 3\0", b"\x37\x7f\x06\x82", b"\x37\x7f\x06\x83", b"\xd9\xd5\x05\xf9\x20\xa1\x63\xd7")
PERSONAL = re.compile(
    r"(?i)(?:/home/[\w.-]+/|/Users/[\w.-]+/|[A-Z]:[\\/]Users[\\/][^\\/\s]+[\\/])"
    r"|(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])"
    r"|\b(?:chat_id|phone_number|hardware_serial|serial_number|telegram_id)\b['\"]?\s*[:=]\s*['\"]?[-+]?\d{6,}"
    r"|\b(?:lat(?:itude)?|lon(?:gitude)?)\b['\"]?\s*[:=]\s*['\"]?[+-]?\d{1,3}\.\d{4,}"
)
MAIL = re.compile(r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}\b")
BANNED = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:[.]|$)|private/|secrets/|logs/|exports/|snapshots/|backups?/|credentials[.])"
    r"|[.](?:sqlite\w*|db\d*|s3db|dump|backup|wal|shm|journal|jsonl|csv|tsv|bak|zip|tgz|gz|tar|key|pem|pfx|p12|log|session|pdf|png|jpg|fit|gpx|mp[34]|wav)(?:$|[-.])"
)


def finding(path, data):
    if BANNED.search(path) or path.endswith(("-journal", "-wal", "-shm")):
        return "private file type"
    if data.startswith(SQLITE) or b"\0" in data:
        return "database or binary"
    try:
        text = data.decode()
    except UnicodeDecodeError:
        return "invalid encoding"

    if PERSONAL.search(text) or MAIL.search(text):
        return "possible personal value"
    if text.startswith("version https://git-lfs.github.com/spec/"):
        return "external object"
    return None


def git(*args):
    return subprocess.check_output(["git", *args])


def check():
    errors = Counter()
    seen = set()
    for entry in git("ls-tree", "-r", "-z", "HEAD").split(b"\0"):
        if not entry:
            continue
        meta, raw = entry.split(b"\t", 1)
        mode, kind, oid = meta.decode().split()
        path = raw.decode("utf-8", "replace")
        if kind != "blob" or mode not in ("100644", "100755") or path not in FILES:
            errors["unexpected file or mode"] += 1
            continue
        seen.add(path)
        if int(git("cat-file", "-s", oid)) > 2_000_000:
            errors["oversized blob"] += 1
            continue
        issue = finding(path, git("cat-file", "blob", oid))
        if issue:
            errors[issue] += 1
    if seen != FILES:
        errors["missing file"] += len(FILES - seen)
    if errors:
        raise SystemExit(f"Review required. Counts by category {dict(errors)}")
    print(f"Checked {len(seen)} tracked source files.")


def self_test():
    for path, data in (
        ("exports/sample.txt", b"sample"), ("sample.db-wal", b""),
        ("test.txt", SQLITE[0]), ("some.sql", b"empty\0"),
        ("README.md", b"/home/" + b"example/workspace"),
        ("demo.py", b"contact@" + b"mail.invalid"),
        ("test.py", b"chat_id = " + b"1" * 7),
    ):
        if not finding(path, data):
            raise RuntimeError("Missed synthetic privacy case")
    if finding("tests/example.py", b"print('synthetic')"):
        raise RuntimeError("Unexpected positive")


if __name__ == "__main__":
    self_test()
    check()
