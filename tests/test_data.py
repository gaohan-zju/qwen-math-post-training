"""Offline checks for the datasets and the final-answer scorer used in the experiments."""

from fractions import Fraction
import json
import unittest

from math_data import ROOT, digest, explicit_final_answer, final_answer, read_set
from prepare_holdout import OFFICIAL_TEST_SIZE, normalize


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


class ExperimentDataTests(unittest.TestCase):
    def test_final_answer_accepts_explicit_formats(self):
        self.assertEqual(final_answer("Working\n#### 1,000"), Fraction(1000))
        self.assertEqual(explicit_final_answer("Working\nThe answer is 3/4."), Fraction(3, 4))

    def test_final_answer_ignores_intermediate_numbers_and_duplicate_markers(self):
        self.assertIsNone(explicit_final_answer("2 plus 3 equals 5"))
        self.assertIsNone(explicit_final_answer("#### 8\n#### 9"))

    def test_training_and_rollout_splits_are_disjoint(self):
        probe, _ = read_set(ROOT / "data", "probe")
        rollout, _ = read_set(ROOT / "data", "train")
        reserved = {row["id"] for row in [*probe, *rollout]}
        self.assertEqual(len(reserved), 576)
        small = ROOT / "math_sft/train.jsonl"
        large = ROOT / "math_sft_2048/train.jsonl"
        rows = read_rows(large)
        self.assertTrue(large.read_bytes().startswith(small.read_bytes()))
        self.assertEqual(len(rows), 2048)
        self.assertTrue(reserved.isdisjoint(row["id"] for row in rows))

    def test_heldout_splits_cover_official_test_ids_once(self):
        ids, questions = set(), set()
        for name, expected in (
            ("holdout", 128), ("confirm", 128), ("scaling_holdout", 128), ("remaining_holdout", 935),
        ):
            directory = ROOT / name
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            path = directory / "pairs.jsonl"
            self.assertEqual(digest(path), manifest["pairs_sha256"])
            rows = read_rows(path)
            self.assertEqual(len(rows), expected)
            for row in rows:
                question = normalize(row["question"])
                self.assertNotIn(row["id"], ids)
                self.assertNotIn(question, questions)
                ids.add(row["id"])
                questions.add(question)
        self.assertEqual(ids, {f"gsm8k-test-{i:05d}" for i in range(1, OFFICIAL_TEST_SIZE + 1)})

    def test_budget_validation_excludes_training_questions(self):
        directory = ROOT / "budget_dev"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        path = directory / "pairs.jsonl"
        rows = read_rows(path)
        ids = {row["id"] for row in rows}
        questions = {normalize(row["question"]) for row in rows}
        self.assertEqual(len(rows), manifest["count"])
        self.assertEqual(len(ids), 256)
        self.assertEqual(len(questions), 256)
        self.assertEqual(digest(path), manifest["pairs_sha256"])
        for name, expected_hash in manifest["exclusions_sha256"].items():
            excluded = ROOT / name
            self.assertEqual(digest(excluded), expected_hash)
            for row in read_rows(excluded):
                question = row["question"] if "question" in row else next(
                    item["content"] for item in row["messages"] if item["role"] == "user"
                )
                self.assertNotIn(row["id"], ids)
                self.assertNotIn(normalize(question), questions)

    def test_preference_data_matches_its_manifests(self):
        ids = {}
        for name, filename, expected in (
            ("data", "train.jsonl", 256), ("validation_pairs", "pairs.jsonl", 63),
        ):
            directory = ROOT / "dpo" / name
            path = directory / filename
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(digest(path), manifest["pairs_sha256"])
            ids[name] = {row["source_line"] for row in read_rows(path)}
            self.assertEqual(len(ids[name]), expected)
        self.assertTrue(ids["data"].isdisjoint(ids["validation_pairs"]))
