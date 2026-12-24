"""Run a pinned Linux tool without installation or persistent caches."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

# Exact release assets and their published SHA-256 digests.
TOOLS = {
    "actionlint": ("rhysd/actionlint/releases/download/v1.7.12/actionlint_1.7.12_linux_amd64.tar.gz", "8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8"),
    "gitleaks": ("gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz", "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"),
    "ruff": ("astral-sh/ruff/releases/download/0.17.8/ruff-x86_64-unknown-linux-gnu.tar.gz", "eb8f0373b712c82e328f85665d1db98ca3442c7e3a7bf6ba64bc9cbaaf94d5d5"),
}


def run(name, args):
    asset, checksum = TOOLS[name]
    url = "https://github.com/" + asset
    with tempfile.TemporaryDirectory() as work:
        archive = Path(work) / "tool.tar.gz"
        subprocess.run(["curl", "--disable", "--proto", "=https", "--proto-redir", "=https",
                        "--location", "--fail", "--silent", "--show-error", "--retry", "3",
                        "--max-time", "90", "--max-filesize", "50000000",
                        "--output", str(archive), url], check=True)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != checksum:
            raise RuntimeError("Tool digest mismatch")
        binary = Path(work) / name
        with tarfile.open(archive, "r:gz") as tar:
            member, = [item for item in tar if item.isfile() and Path(item.name).name == name]
            if member.size > 200_000_000:
                raise RuntimeError("Unexpected binary size")
            with tar.extractfile(member) as src, binary.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        binary.chmod(0o700)
        return subprocess.run([str(binary), *args], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1], sys.argv[2:]))
