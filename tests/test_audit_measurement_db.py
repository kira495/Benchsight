import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_measurement_db.py"
SPEC = importlib.util.spec_from_file_location("audit_measurement_db", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class MeasurementDBAuditTests(unittest.TestCase):
    def test_audit_finds_eligible_pair_and_repeat(self):
        with tempfile.TemporaryDirectory() as temp_directory:
            root = Path(temp_directory)
            collection = root / "example"
            collection.mkdir()

            item_ids = [f"item-{index:03d}" for index in range(80)]
            pd.DataFrame(
                [
                    {
                        "benchmark_id": "benchmark-1",
                        "name": "Example",
                        "version": "1",
                        "response_type": "binary",
                        "response_scale": "{0, 1}",
                        "categorical": True,
                    }
                ]
            ).to_parquet(collection / "benchmarks.parquet", index=False)
            pd.DataFrame(
                {
                    "item_id": item_ids,
                    "benchmark_id": "benchmark-1",
                    "content": [f"Question {index}" for index in range(80)],
                    "item_features": "",
                }
            ).to_parquet(collection / "items.parquet", index=False)
            pd.DataFrame(
                [
                    {
                        "subject_id": "subject-1",
                        "normalized_name": "Model",
                        "provider": "Provider",
                        "harness": "Harness",
                        "reasoning_effort": "low",
                    }
                ]
            ).to_parquet(collection / "subjects.parquet", index=False)
            responses = [
                {
                    "response_id": f"response-{index:03d}",
                    "subject_id": "subject-1",
                    "item_id": item_id,
                    "benchmark_id": "benchmark-1",
                    "response": index % 2,
                }
                for index, item_id in enumerate(item_ids)
            ]
            responses.append({**responses[0], "response_id": "repeat"})
            pd.DataFrame(responses).to_parquet(collection / "response.parquet", index=False)

            audit, pairs = MODULE.audit_dataset(root)
            report = MODULE.render_markdown(audit, pairs)

        self.assertEqual(81, audit["totals"]["response_rows"])
        self.assertEqual(1, audit["totals"]["adaptation_eligible_pairs"])
        self.assertEqual(1, audit["totals"]["categorical_adaptation_eligible_pairs"])
        self.assertEqual(0, audit["totals"]["out_of_range_response_rows"])
        self.assertEqual(0, audit["totals"]["unknown_item_rows"])
        self.assertEqual(1, audit["collections"][0]["repeated_response_rows"])
        self.assertIn("Adaptation-eligible pairs", report)
        self.assertIn("`subject-1`", report)


if __name__ == "__main__":
    unittest.main()
