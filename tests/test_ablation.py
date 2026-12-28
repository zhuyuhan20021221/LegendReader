import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from eval import bench
from legendreader import config, pipeline


class AblationPipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.page_id = "page"
        image_dir = self.root / "images" / "usgs"
        image_dir.mkdir(parents=True)
        self.image = image_dir / f"{self.page_id}.png"
        Image.new("RGB", (100, 200), "white").save(self.image)
        self.pages = mock.patch.object(config, "PAGES", self.root / "images")
        self.pages.start()
        self.anchor = {
            "entry_idx": 0,
            "line_idx": 0,
            "bbox": [30.0, 20.0, 80.0, 30.0],
            "text": "Sandstone",
            "sim": 1.0,
        }

    def tearDown(self):
        self.pages.stop()
        self.tmp.cleanup()

    def _run_page(self, **kwargs):
        text_response = {
            "content": json.dumps({
                "rows": [{"ref": "u00", "desc_text": "Sandstone", "desc_box": [300, 100, 800, 150]}]
            }),
            "finish_reason": "stop",
            "usage": {},
        }
        with (
            mock.patch.object(pipeline, "s1_observe", return_value=([{"desc_first_line": "Sandstone", "kind": "rect"}], {})),
            mock.patch.object(pipeline.ocr, "run", return_value=[{"bbox": self.anchor["bbox"], "text": "Sandstone", "score": 1.0}]),
            mock.patch.object(pipeline, "s2_anchor", return_value=([self.anchor], [])),
            mock.patch.object(pipeline, "s3_layout", side_effect=AssertionError("S3 must be skipped")) if kwargs.get("no_partition") else mock.patch.object(
                pipeline,
                "s3_layout",
                return_value={
                    "chunks": [{"chunk_id": "c00", "entry_ids": ["u00"], "bbox": [0, 0, 1000, 1000]}],
                    "warnings": [],
                    "raw": {},
                    "image": Image.open(self.image).convert("RGB"),
                },
            ),
            mock.patch.object(pipeline.vlm, "call", return_value=text_response) as call,
            mock.patch.object(pipeline, "s4_symbol", return_value=({"u00": [100, 100, 200, 150]}, {})),
        ):
            result = pipeline.run_page(
                self.page_id,
                runs_root=self.root / "runs",
                **kwargs,
            )
        return result, call

    def test_cli_accepts_independent_ablation_switches(self):
        args = bench.build_parser().parse_args([
            "pipeline", "--system", "legendreader", "--no-partition"
        ])
        self.assertTrue(args.no_partition)
        self.assertFalse(args.model_text_box)
        args = bench.build_parser().parse_args([
            "pipeline", "--system", "legendreader", "--model-text-box"
        ])
        self.assertTrue(args.model_text_box)
        self.assertFalse(args.no_partition)

    def test_no_partition_skips_s3_and_reads_full_page(self):
        result, call = self._run_page(no_partition=True)
        self.assertEqual(result["chunks"], 1)
        self.assertEqual(result["units"], 1)
        for item in call.call_args_list:
            prompt = item.kwargs.get("prompt", "")
            self.assertNotIn("rectangular layout partitioning", prompt)
        s3 = json.loads((self.root / "runs" / "pages" / self.page_id / "s3.json").read_text())
        self.assertEqual(s3["chunks"][0]["bbox"], [0.0, 0.0, 100.0, 200.0])
        self.assertEqual(s3["chunks"][0]["rows"], ["u00"])
        chunk_dir = self.root / "runs" / "pages" / self.page_id / "chunks"
        self.assertTrue((chunk_dir / "c00.png").is_file())
        self.assertFalse((chunk_dir / "c00_2x.png").exists())

    def test_model_text_box_replaces_ocr_box_without_changing_symbol(self):
        result, _ = self._run_page(model_text_box=True)
        self.assertEqual(result["units"], 1)
        records = json.loads((self.root / "runs" / "pages" / self.page_id / "records.json").read_text())
        self.assertEqual(records[0]["text"], [300.0, 100.0, 800.0, 150.0])
        self.assertEqual(records[0]["symbol"], [100, 100, 200, 150])


if __name__ == "__main__":
    unittest.main()
