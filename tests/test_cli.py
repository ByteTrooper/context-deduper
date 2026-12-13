import contextlib
import io
import json
import os
import tempfile
import unittest

from context_deduper.cli import main


def run_cli(argv):
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class DemoTests(unittest.TestCase):
    def test_default_run(self):
        code, out, _ = run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("chunks in: 7", out)
        self.assertIn("dropped chunk 1", out)
        self.assertIn("dropped chunk 6: empty", out)

    def test_lower_threshold_drops_paraphrase(self):
        code, out, _ = run_cli(["--threshold", "0.6", "demo"])
        self.assertEqual(code, 0)
        self.assertIn("chunks in: 7  out: 4", out)
        self.assertIn("dropped chunk 2", out)

    def test_containment_mode(self):
        code, out, _ = run_cli(["--mode", "containment", "demo"])
        self.assertEqual(code, 0)
        self.assertIn("dropped chunk 3", out)

    def test_json_output(self):
        code, out, _ = run_cli(["demo", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["report"]["chunks_in"], 7)
        self.assertTrue(payload["dropped"])
        self.assertEqual(payload["kept_indices"], sorted(payload["kept_indices"]))

    def test_show_kept(self):
        code, out, _ = run_cli(["demo", "--show-kept"])
        self.assertEqual(code, 0)
        self.assertIn("kept indices:", out)

    def test_bad_threshold(self):
        code, _, err = run_cli(["--threshold", "2", "demo"])
        self.assertEqual(code, 2)
        self.assertTrue(err)


class FileTests(unittest.TestCase):
    def write_json(self, tmp, payload):
        path = os.path.join(tmp, "chunks.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        return path

    def test_run_on_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_json(
                tmp,
                [
                    "alpha beta gamma delta epsilon",
                    "alpha beta gamma delta epsilon",
                    "one two three four five",
                ],
            )
            code, out, _ = run_cli(["run", path])
        self.assertEqual(code, 0)
        self.assertIn("chunks in: 3  out: 2", out)

    def test_missing_file(self):
        code, _, err = run_cli(["run", "/nonexistent/chunks.json"])
        self.assertEqual(code, 2)
        self.assertTrue(err)

    def test_file_not_a_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_json(tmp, {"chunks": []})
            code, _, err = run_cli(["run", path])
        self.assertEqual(code, 2)
        self.assertIn("list of strings", err)

    def test_file_with_non_strings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_json(tmp, ["ok", 5])
            code, _, err = run_cli(["run", path])
        self.assertEqual(code, 2)
        self.assertIn("list of strings", err)


if __name__ == "__main__":
    unittest.main()
