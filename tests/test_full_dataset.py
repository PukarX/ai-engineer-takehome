import json
import unittest
from pathlib import Path

from engine import ROOT, ReplyEngine, load_records
from evaluate import field_metrics, effective_label, script_ok


class FullDatasetAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_records()
        cls.overrides = json.loads((ROOT / "eval" / "label_overrides.json").read_text(encoding="utf-8"))
        engine = ReplyEngine()
        cls.outputs = [engine.handle(record) for record in cls.records]
        cls.by_id = {item["id"]: item for item in cls.outputs}

    def test_all_60_records_produce_valid_output(self):
        self.assertEqual(len(self.records), 60)
        self.assertEqual(len(self.outputs), 60)
        for output in self.outputs:
            self.assertIn(output["status"], {"answered", "refused", "no_question"})
            self.assertEqual(output["provider_calls"], 0)
            self.assertEqual(output["tokens"]["total"], 0)
            self.assertEqual(set(output["lead_fields"]), {"name", "phone", "preferred_branch"})

    def test_lead_capture_exact_match_after_documented_label_fixes(self):
        result = field_metrics(self.records, self.outputs, self.overrides)
        for field, scores in result.items():
            self.assertEqual(scores["precision"], 1.0, field)
            self.assertEqual(scores["recall"], 1.0, field)

    def test_answerability_and_refusal_contract(self):
        for record in self.records:
            label = effective_label(record, self.overrides)
            output = self.by_id[record["id"]]
            if label is True:
                self.assertEqual(output["status"], "answered", record["id"])
            elif label is False:
                self.assertEqual(output["status"], "refused", record["id"])
            else:
                self.assertEqual(output["status"], "no_question", record["id"])

    def test_every_answer_has_expected_source_and_verifiable_evidence(self):
        for record in self.records:
            if effective_label(record, self.overrides) is not True:
                continue
            output = self.by_id[record["id"]]
            audit = output["answer_evidence"]
            self.assertIn(audit["doc_id"], record["kb_doc_ids"], record["id"])
            source = (ROOT / "kb" / audit["doc_id"]).read_text(encoding="utf-8")
            self.assertTrue(all(part in source for part in audit["source_paragraphs"]), record["id"])

    def test_reply_script_matches_all_60_labels(self):
        for record in self.records:
            output = self.by_id[record["id"]]
            self.assertTrue(
                script_ok(output["reply"], record["expected_reply_script"]),
                record["id"],
            )


if __name__ == "__main__":
    unittest.main()
