#!/usr/bin/env python3
"""Launch one disposable Linux voter over a private, host-key-checked SSH pipe.

Only use on hosts where you have permission to run the example. The same
executable must run on all three machines. No installation or SSH port
forwarding is needed. Standard output is a binary control channel.
"""

import hashlib
import ipaddress
import json
import os
import re
import select
import shlex
import subprocess
import sys
import zlib
from pathlib import Path

# Run this supervisor unprivileged. A voter can exit abruptly, so its parent
# owns the directory, removes the journal and propagates the exact exit code.
SUPERVISOR = """
import hashlib, os, resource, subprocess, sys, tempfile, zlib
if os.geteuid() == 0:
    raise SystemExit("Refusing to start a privileged voter")
os.umask(0o077)
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
address, size, digest = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix="acton-voter-") as work:
    exe = os.path.join(work, "split_turn")
    left = int(size)
    decoder = zlib.decompressobj()
    observed = hashlib.sha256()
    with open(exe, "xb") as target:
        while left:
            part = os.read(0, min(65536, left))
            if not part:
                raise SystemExit("Truncated voter executable")
            left -= len(part)
            data = decoder.decompress(part)
            observed.update(data)
            target.write(data)
    if not decoder.eof or observed.hexdigest() != digest:
        raise SystemExit("Voter executable mismatch")
    os.chmod(exe, 0o700)
    env = dict(PATH="/usr/bin:/bin", HOME=work, TMPDIR=work, NO_PROXY="*")
    command = [exe, "--voter", address, work]
    status = subprocess.run(command, cwd=work, env=env, timeout=230).returncode
if status < 0:
    print(f"Voter exited on signal {-status}", file=sys.stderr)
    status = 128 - status
raise SystemExit(status)
"""


def resolve(inventory, names):
    local = inventory["Self"]
    machines = [local, *inventory["Peer"].values()]
    if len(names) != 3 or len(set(names)) != 3:
        raise ValueError(
            "Set ACTON_AGENT_VOTERS to three distinct names separated by commas"
        )
    nodes = []
    for name in names:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name):
            raise ValueError("Use short lowercase Tailscale host names")
        matches = [p for p in machines if p["HostName"] == name]
        if len(matches) != 1:
            raise ValueError(f"{name} is missing or ambiguous")
        peer = matches[0]
        if (
            not peer["Online"]
            or peer["OS"] != "linux"
            or peer["UserID"] != local["UserID"]
        ):
            raise ValueError(f"{name} must be an online Linux host on your account")
        ip = next(
            (
                a
                for a in peer["TailscaleIPs"]
                if ipaddress.ip_address(a) in ipaddress.ip_network("100.64.0.0/10")
            ),
            None,
        )
        if not ip:
            raise ValueError(f"No tailnet IPv4 address for {name}")
        nodes.append((name, ip, peer is local))
    if len({ip for _, ip, _ in nodes}) != 3:
        raise ValueError("Expected three different tailnet addresses")
    return nodes


def launch(node, binary):
    name, address, local = node
    payload = zlib.compress(binary, level=1)
    command = [
        "nice",
        "-n",
        "10",
        "python3",
        "-IB",
        "-c",
        SUPERVISOR,
        address,
        str(len(payload)),
        hashlib.sha256(binary).hexdigest(),
    ]
    if not local:
        remote = (
            'if [ "$(id -u)" = 0 ]; then set -- runuser -u nobody --; '
            'else set --; fi; exec "$@" ' + shlex.join(command)
        )
        command = [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oForwardAgent=no",
            "-oClearAllForwardings=yes",
            "-oConnectTimeout=8",
            "-oControlPath=none",
            "-oServerAliveInterval=10",
            "-oServerAliveCountMax=2",
            f"-oHostKeyAlias={name}",
            f"-oHostName={address}",
            name,
            remote,
        ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as child:
        # Prefix the private pipe with the binary. Forward exactly the bytes
        # from the gateway after it. Never put keys in argv, environment or files.
        with child.stdin as pipe:
            pipe.write(payload)
            pipe.flush()
            while child.poll() is None:
                if select.select([0], [], [], 0.1)[0]:
                    data = os.read(0, 65536)
                    if not data:
                        break
                    pipe.write(data)
                    pipe.flush()
        return child.wait()


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("1", "2", "3"):
        raise SystemExit("Invoke as the split_turn launcher")
    hosts = os.environ["ACTON_AGENT_VOTERS"].split(",")
    status = json.loads(subprocess.check_output(["tailscale", "status", "--json"]))
    node = resolve(status, hosts)[int(sys.argv[1]) - 1]
    binary = Path(os.environ["ACTON_AGENT_BINARY"]).read_bytes()
    print(f"Voter {sys.argv[1]} on {node[0]}", file=sys.stderr, flush=True)
    return launch(node, binary)


if __name__ == "__main__":
    sys.exit(main())
