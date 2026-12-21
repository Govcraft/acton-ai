"""Offline checks for the disposable launcher. No Tailscale or SSH access."""

import copy
import hashlib
import os
import subprocess
import sys
import unittest
import zlib
from pathlib import Path
from typing import ClassVar

from tailscale_voter import SUPERVISOR, resolve


def peer(name, address):
    return {
        "HostName": name,
        "TailscaleIPs": [address],
        "UserID": 7,
        "OS": "linux",
        "Online": True,
    }


class Hosts(unittest.TestCase):
    names = ("gateway", "alpha", "beta")
    inventory: ClassVar[dict] = {
        "Self": peer("gateway", "100.64.0.1"),
        "Peer": {"a": peer("alpha", "100.64.0.2"), "b": peer("beta", "100.64.0.3")},
    }

    def test_preserves_slot_order(self):
        names = ["beta", "gateway", "alpha"]
        self.assertEqual(
            resolve(self.inventory, names),
            [
                ("beta", "100.64.0.3", False),
                ("gateway", "100.64.0.1", True),
                ("alpha", "100.64.0.2", False),
            ],
        )

    def test_rejects_partial_or_repeated_hosts_and_ssh_options(self):
        for bad in (
            self.names[:2],
            ["gateway", "alpha", "alpha"],
            ["gateway", "omega", "beta"],
            ["-X", "alpha", "beta"],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve(self.inventory, bad)

    def test_rejects_ineligible_or_ambiguous_peers(self):
        for patch in (
            {"UserID": 8},
            {"Online": False},
            {"OS": "windows"},
            {"TailscaleIPs": ["192.0.2.5"]},
            {"TailscaleIPs": ["100.64.0.1"]},
            {"HostName": "alpha"},
        ):
            inventory = copy.deepcopy(self.inventory)
            inventory["Peer"]["b"].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                resolve(inventory, self.names)


@unittest.skipUnless(
    sys.platform.startswith("linux") and os.geteuid() != 0, "unprivileged Linux test"
)
class Supervisor(unittest.TestCase):
    def test_preserves_control_bytes_exit_code_and_removes_private_directory(self):
        probe = b'#!/bin/sh\nprintf "%s\\n" "$3"\ncat\nexit 42\n'
        data = zlib.compress(probe)
        control = bytes(range(256))
        result = subprocess.run(
            [
                sys.executable,
                "-IB",
                "-c",
                SUPERVISOR,
                "127.0.0.1",
                str(len(data)),
                hashlib.sha256(probe).hexdigest(),
            ],
            check=False,
            input=data + control,
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 42, result.stderr)
        directory, rest = result.stdout.split(b"\n", 1)
        self.assertEqual(rest, control)
        self.assertTrue(Path(os.fsdecode(directory)).name.startswith("acton-voter-"))
        self.assertFalse(Path(os.fsdecode(directory)).exists())


if __name__ == "__main__":
    unittest.main()
