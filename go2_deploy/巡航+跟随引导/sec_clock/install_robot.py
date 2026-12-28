"""One-time privileged installation. Does not set the clock or start navigation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import subprocess
import sys
import time


def install(user, remote_root, expected_sha256):
    if os.geteuid() != 0:
        raise PermissionError("Run this installer with sudo in an interactive terminal")
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*", user):
        raise ValueError("Invalid account")
    account = pwd.getpwnam(user)
    root = Path(remote_root).resolve(strict=True)
    root.relative_to(Path(account.pw_dir).resolve() / "nav_thesis_sec")
    source = Path(__file__).resolve().with_name("helper.py")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Staged helper hash mismatch")
    destination = Path("/usr/local/lib/sec-clock")
    state = Path("/var/lib/sec-clock")
    for folder in (destination, state):
        if folder.is_symlink():
            raise ValueError("Refusing symlink installation directory")
        folder.mkdir(mode=0o755, exist_ok=True)
        os.chown(folder, 0, 0); folder.chmod(0o755)
    files = {
        destination / "helper.py": (raw, 0o644),
        Path("/etc/sec-clock.json"): (json.dumps(dict(remote_root=str(root), user=user)).encode(), 0o644),
        Path("/etc/sudoers.d/sec-clock"): (
            (user + " ALL=(root) NOPASSWD: /usr/bin/python3 -I /usr/local/lib/sec-clock/helper.py\n").encode(), 0o440),
    }
    # Validate sudo syntax before changing the active policy.
    staged_rule = state / "sudoers.check"
    staged_rule.write_bytes(files[Path("/etc/sudoers.d/sec-clock")][0])
    staged_rule.chmod(0o440)
    try:
        subprocess.run(["/usr/sbin/visudo", "-cf", str(staged_rule)], check=True)
    finally:
        staged_rule.unlink(missing_ok=True)
    backup = state / ("install-backup-" + str(time.time_ns()))
    backup.mkdir(mode=0o700)
    replaced = []
    try:
        for index, (path, (content, mode)) in enumerate(files.items()):
            if path.is_symlink():
                raise ValueError("Refusing symlink installation target")
            if path.exists():
                shutil.copy2(path, backup / str(index))
            temp = path.with_name(path.name + ".sec-install.tmp")
            # Exclusive creation avoids following a pre-existing temporary symlink.
            with temp.open("xb") as stream:
                stream.write(content)
            os.chown(temp, 0, 0); temp.chmod(mode); temp.replace(path)
            replaced.append((index, path))
        subprocess.run(["/usr/sbin/visudo", "-cf", "/etc/sudoers"], check=True)
    except Exception:
        for index, path in reversed(replaced):
            saved = backup / str(index)
            if saved.exists():
                saved.replace(path)
            else:
                path.unlink()
        raise
    print(json.dumps(dict(installed=True, helper_sha256=expected_sha256,
                         clock_changed=False, backup=str(backup))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True)
    parser.add_argument("--remote-root", required=True)
    parser.add_argument("--helper-sha256", required=True)
    args = parser.parse_args()
    install(args.user, args.remote_root, args.helper_sha256)

if __name__ == "__main__":
    main()
