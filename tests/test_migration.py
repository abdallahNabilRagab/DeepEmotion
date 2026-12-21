import json
import tempfile
import unittest
from pathlib import Path
from src.config import LABELS,PIPELINE_VERSION
from src.migration import import_run,NOTEBOOK

class MigrationTests(unittest.TestCase):
    def test_import_and_idempotence(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"v1"; dst=Path(tmp)/"v2"
            files={"main.py":"", "artifacts/selected/model.keras":"FAKE-UNIT-TEST-BYTES",
                   "artifacts/selected/preprocessing.json":json.dumps({"labels":LABELS,"pipeline_version":PIPELINE_VERSION}),
                   "artifacts/selected/selection.json":"{}","results/test_metrics.json":"{}",
                   "results/validation_comparison.csv":"id\n",
                   "data/train.csv":"text,label\n",
                   str(NOTEBOOK):json.dumps({"cells":[{"cell_type":"code","execution_count":1,"outputs":[]}]})}
            for rel,body in files.items():
                p=src/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(body,encoding="utf-8")
            destnb=dst/NOTEBOOK;destnb.parent.mkdir(parents=True,exist_ok=True)
            destnb.write_text('{"cells":[]}',encoding="utf-8")
            self.assertEqual(import_run(src,dst),7)
            self.assertEqual(import_run(src,dst),0)
            self.assertEqual((dst/"artifacts/selected/model.keras").read_bytes(),(src/"artifacts/selected/model.keras").read_bytes())
            (dst/"results/test_metrics.json").write_text('different', encoding="utf-8")
            with self.assertRaises(FileExistsError):import_run(src,dst)

    def test_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                import_run(Path(tmp)/"missing",Path(tmp)/"new")
