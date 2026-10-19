from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("hadoop_worker", ROOT / "hadoop" / "hadoop_worker.py")
worker = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(worker)


class ValidationTests(unittest.TestCase):
    def test_millisecond_timestamp_is_repaired(self):
        value, repaired = worker.normalize_timestamp("978300761000")
        self.assertEqual(value, 978300761)
        self.assertTrue(repaired)

    def test_future_and_missing_timestamp_are_rejected(self):
        self.assertEqual(worker.normalize_timestamp("4102444800"), (None, False))
        self.assertEqual(worker.normalize_timestamp("-1"), (None, False))

    def test_alternate_rating_delimiter_is_unambiguous(self):
        fields, schema_ok, alternate = worker.split_fields("1,2,5,978300761", "ratings", "dat")
        self.assertEqual(fields, ["1", "2", "5", "978300761"])
        self.assertFalse(schema_ok)
        self.assertTrue(alternate)

    def test_movie_commas_are_not_used_as_delimiters(self):
        fields, schema_ok, alternate = worker.split_fields("1,Toy Story,Comedy", "movies", "dat")
        self.assertFalse(schema_ok)
        self.assertFalse(alternate)

    def test_domain_validation_preserves_zip_as_text(self):
        item = worker.validate("users", ["1", "F", "25", "4", "01234"], True, False)
        self.assertEqual(item["normalized"], (1, "F", 25, 4, "01234"))


class WorkerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        (self.directory / "users.dat").write_text(
            "1::F::25::4::01234\n1::F::25::4::01234\n2::M::18::10::12345\n2::F::18::10::12345\n3::X::30::99::ABCDE\n",
            encoding="latin-1",
        )
        (self.directory / "movies.dat").write_text(
            "1::Toy Story (1995)::Animation|Comedy\n1::Toy Story (1995)::Animation|Comedy\n2::Broken (1999)::Drama|UnknownGenre\n",
            encoding="latin-1",
        )
        (self.directory / "ratings.dat").write_text(
            "1::1::5::978300761\n1::1::5::978300761\n1::1::4::978300762000\n2::1::5::978300763\n1::2::5::978300764\n1::1::6::978300765\n",
            encoding="latin-1",
        )

    def tearDown(self):
        self.temp.cleanup()

    def run_worker(self, mode: str) -> list[tuple[str, str]]:
        result = subprocess.run(
            [sys.executable, str(ROOT / "hadoop" / "hadoop_worker.py"), "--mode", mode,
             "--users", "users.dat", "--movies", "movies.dat", "--ratings", "ratings.dat"],
            cwd=self.directory, input="run\n", text=True, encoding="utf-8", capture_output=True, check=True,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        return [tuple(line.split("\t", 1)) for line in result.stdout.splitlines()]

    def test_cleaning_classifies_every_input_row_once(self):
        output = self.run_worker("clean")
        metadata = json.loads(next(payload for tag, payload in output if tag == "META"))
        for table, values in metadata["counts"].items():
            self.assertEqual(values["input"], values["cleaned"] + values["duplicate"] + values["quarantine"], table)
        self.assertEqual(metadata["counts"]["users"]["duplicate"], 1)
        self.assertGreater(metadata["counts"]["ratings"]["quarantine"], 0)

    def test_evaluation_has_all_five_dimensions(self):
        output = self.run_worker("evaluate")
        report = json.loads(next(payload for tag, payload in output if tag == "PROFILE"))
        self.assertEqual(set(report["scores"]), {"Accurate", "Complete", "Unique", "Consistent", "Up-to-date"})
        self.assertTrue(all(0 <= value <= 100 for value in report["scores"].values()))


if __name__ == "__main__":
    unittest.main()
