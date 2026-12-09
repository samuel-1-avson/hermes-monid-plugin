"""What command line the plugin builds for one CLI call. Nothing here calls Monid.

The case worth a test is npm's Windows shim. ``shutil.which("monid")`` finds ``monid.cmd``, and
spawning that file from a process with no console attached answers "Access is denied." before
node starts, so the plugin runs node on the package entry instead.
"""

import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("monid_core_spawn_under_test", ROOT / "core.py")
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)

NODE = str(Path(tempfile.gettempdir()) / "node")


class Spawn(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prefix = Path(self.tmp.name)
        self.saved = os.environ.get("MONID_CLI")
        self.addCleanup(self.restore)

    def restore(self):
        if self.saved is None:
            os.environ.pop("MONID_CLI", None)
        else:
            os.environ["MONID_CLI"] = self.saved

    def package(self, bin_field=None, entry=True):
        """The prefix npm installs into, with the .cmd shim beside it."""
        shim = self.prefix / "monid.cmd"
        shim.write_text("@ECHO off")
        os.environ["MONID_CLI"] = str(shim)
        root = self.prefix / "node_modules" / "@monid-ai" / "cli"
        (root / "dist").mkdir(parents=True)
        meta = {"name": "@monid-ai/cli", "version": "0.2.0"}
        if bin_field is not None:
            meta["bin"] = bin_field
        (root / "package.json").write_text(json.dumps(meta))
        if entry:
            (root / "dist" / "index.js").write_text("// entry\n")
        return root

    def node(self, found=NODE):
        return mock.patch.object(core.shutil, "which",
                                 side_effect=lambda name, path=None: found if name == "node" else None)

    def test_the_shim_is_replaced_by_node_on_the_entry(self):
        root = self.package({"monid": "dist/index.js"})
        with self.node():
            argv = core.cli_argv(["balance", "--json"])
        self.assertEqual(argv, [NODE, str(root / "dist" / "index.js"), "balance", "--json"])

    def test_a_string_bin_field_reads_the_same_as_a_map(self):
        root = self.package("dist/index.js")
        with self.node():
            argv = core.cli_argv(["inspect", "-p", "apify", "-e", "/x"])
        self.assertEqual(argv[:2], [NODE, str(root / "dist" / "index.js")])

    def test_an_entry_missing_from_disk_falls_back_to_the_shim(self):
        self.package({"monid": "dist/gone.js"})
        with self.node():
            argv = core.cli_argv(["balance"])
        self.assertEqual(argv, [os.environ["MONID_CLI"], "balance"])

    def test_a_package_with_no_bin_field_falls_back_to_the_shim(self):
        self.package()
        with self.node():
            argv = core.cli_argv(["balance"])
        self.assertEqual(argv, [os.environ["MONID_CLI"], "balance"])

    def test_without_node_the_shim_is_still_tried(self):
        self.package({"monid": "dist/index.js"})
        with self.node(found=None):
            argv = core.cli_argv(["balance"])
        self.assertEqual(argv, [os.environ["MONID_CLI"], "balance"])

    def test_an_ordinary_binary_is_used_as_it_is(self):
        exe = self.prefix / "monid"
        exe.write_text("#!/bin/sh\n")
        os.environ["MONID_CLI"] = str(exe)
        with self.node():
            argv = core.cli_argv(["balance"])
        self.assertEqual(argv, [str(exe), "balance"])

    def test_no_cli_at_all_is_said_plainly(self):
        os.environ.pop("MONID_CLI", None)
        with mock.patch.object(core.shutil, "which", return_value=None):
            with self.assertRaises(core.MonidError) as caught:
                core.cli_argv(["balance"])
        self.assertEqual(caught.exception.code, "CLI_MISSING")

    def test_the_packaged_node_is_skipped(self):
        def fake_which(name, path=None):
            if name != "node":
                return None
            if "WindowsApps" in (path or ""):
                return r"C:\Program Files\WindowsApps\pkg\node.EXE"
            return r"C:\Program Files\nodejs\node.exe"

        with mock.patch.object(core.shutil, "which", side_effect=fake_which):
            self.assertEqual(core._node(), r"C:\Program Files\nodejs\node.exe")

    def test_a_node_outside_the_package_is_used_as_it_is(self):
        with mock.patch.object(core.shutil, "which", return_value="/usr/local/bin/node"):
            self.assertEqual(core._node(), "/usr/local/bin/node")

    def test_the_packaged_node_is_the_last_resort(self):
        packaged = r"C:\Program Files\WindowsApps\pkg\node.EXE"
        with mock.patch.object(core.shutil, "which", return_value=packaged):
            self.assertEqual(core._node(), packaged)

    def test_cli_spends_the_same_command_line(self):
        root = self.package({"monid": "dist/index.js"})
        seen = {}

        def fake_run(argv, **kwargs):
            seen["argv"] = argv

            class Done:
                returncode = 0
                stdout = '{"ok": true}'
                stderr = ""

            return Done()

        with self.node(), mock.patch.object(core.subprocess, "run", side_effect=fake_run):
            core.cli("balance")
        self.assertEqual(seen["argv"], [NODE, str(root / "dist" / "index.js"), "balance", "--json"])

    def test_the_version_check_spends_the_same_command_line(self):
        root = self.package({"monid": "dist/index.js"})
        seen = {}

        def fake_run(argv, **kwargs):
            seen["argv"] = argv

            class Done:
                stdout = "0.2.0\n"

            return Done()

        core._cache.clear()
        self.addCleanup(core._cache.clear)
        with self.node(), mock.patch.object(core.subprocess, "run", side_effect=fake_run):
            self.assertEqual(core.cli_version(), "0.2.0")
        self.assertEqual(seen["argv"], [NODE, str(root / "dist" / "index.js"), "--version"])

    def test_a_free_run_spends_the_same_command_line(self):
        root = self.package({"monid": "dist/index.js"})
        seen = {}
        free = {"type": "PER_CALL", "amount": {"value": 0, "currency": "USD"}}

        def fake_run(argv, **kwargs):
            seen["argv"] = argv

            class Done:
                returncode = 0
                stdout = json.dumps({"runId": "run_abcdefgh01", "status": "COMPLETED",
                                     "cost": {"value": 0, "currency": "USD"}})
                stderr = ""

            return Done()

        with (self.node(),
              mock.patch.object(core, "free_paused", return_value=None),
              mock.patch.object(core, "inspect", return_value={"price": free}),
              mock.patch.object(core, "_free_turn", return_value=contextlib.nullcontext()),
              mock.patch.object(core.subprocess, "run", side_effect=fake_run)):
            core.run_free("sft", "/free/reddit/search", {"body": {"query": "ramen"}})
        self.assertEqual(seen["argv"][:2], [NODE, str(root / "dist" / "index.js")])
        self.assertEqual(seen["argv"][2:6], ["run", "-p", "sft", "-e"])
        self.assertEqual(seen["argv"][-1], "--json")
