import os
import pickle
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api import atomic_file, reactions, workspace
from api.atomic_file import atomic_write


class AtomicWriteTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "state")

    def _write(self, text):
        with atomic_write(self.path) as fp:
            fp.write(text)

    def _read(self):
        with open(self.path, encoding="utf-8") as fp:
            return fp.read()

    def test_replaces_content_and_leaves_no_temp_file(self):
        self._write("하나")
        self._write("둘")
        self.assertEqual(self._read(), "둘")
        self.assertEqual(os.listdir(self.dir.name), ["state"])

    def test_failure_midway_keeps_previous_file(self):
        self._write("이전")
        with self.assertRaises(RuntimeError):
            with atomic_write(self.path) as fp:
                fp.write("쓰다 만")
                raise RuntimeError
        self.assertEqual(self._read(), "이전")
        self.assertEqual(os.listdir(self.dir.name), ["state"])

    def test_syncs_to_disk_before_replacing(self):
        calls = []
        real_sync, real_replace = os.fsync, os.replace
        with mock.patch.object(atomic_file.os, "fsync", lambda fd: (calls.append("fsync"), real_sync(fd))), \
             mock.patch.object(atomic_file.os, "replace", lambda a, b: (calls.append("replace"), real_replace(a, b))):
            self._write("값")
        self.assertEqual(calls, ["fsync", "replace"])

    def test_retries_when_file_is_briefly_locked(self):
        real, tries = os.replace, []

        def locked_twice(a, b):
            tries.append(1)
            if len(tries) < 3:
                raise PermissionError
            real(a, b)

        with mock.patch.object(atomic_file.os, "replace", locked_twice), \
             mock.patch.object(atomic_file.time, "sleep"):
            self._write("값")
        self.assertEqual((self._read(), len(tries)), ("값", 3))


class CallersKeepOldFileTest(unittest.TestCase):
    """쓰는 도중 실패해도 이전 상태 파일이 남는지."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def test_old_paper_set(self):
        template = os.path.join(self.dir.name, "old_{}.pickle")
        ws = workspace.Workspace.__new__(workspace.Workspace)
        ws.workspace, ws.old_paper_set = "lab", set()
        with mock.patch.object(workspace, "OLD_PAPER_SET_PATH", template):
            ws._update_old_paper_set("A")

            def broken(obj, fp):
                fp.write(b"\0\0")
                raise OSError

            with mock.patch.object(workspace.pickle, "dump", broken), self.assertRaises(OSError):
                ws._update_old_paper_set("B")
            self.assertEqual(ws._get_old_paper_set(), {"A"})

    def test_reaction_store(self):
        path = os.path.join(self.dir.name, "papers.json")
        reactions.save_store({"1": {"paper_info": "논문"}}, path)
        with self.assertRaises(TypeError):
            reactions.save_store({"1": {"paper_info": object()}}, path)
        self.assertEqual(reactions.load_store(path), {"1": {"paper_info": "논문"}})


if __name__ == "__main__":
    unittest.main()
