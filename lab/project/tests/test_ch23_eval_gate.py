"""Test the held-out command gate without touching frozen test data."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_ch23 as command


class HeldoutCommandGateTests(unittest.TestCase):
    def test_existing_output_blocks_before_checkpoint_loading(self):
        with TemporaryDirectory() as temp:
            out=Path(temp)/"result.json"
            out.write_bytes(b"protected")
            with patch.object(sys,"argv",["evaluate_ch23.py","--output",str(out)]), \
                 patch.object(command,"open_selected_checkpoint") as open_ckpt, \
                 patch.object(command,"build_packed_dataset") as build:
                with self.assertRaises(FileExistsError):
                    command.main()
                open_ckpt.assert_not_called()
                build.assert_not_called()
            self.assertEqual(out.read_bytes(),b"protected")

    def test_concurrent_claim_blocks_before_checkpoint_loading(self):
        with TemporaryDirectory() as temp:
            out=Path(temp)/"result.json"
            claim=out.with_name(out.name+".in_progress")
            claim.touch()
            with patch.object(sys,"argv",["evaluate_ch23.py","--output",str(out)]), \
                 patch.object(command,"open_selected_checkpoint") as open_ckpt:
                with self.assertRaises(FileExistsError):
                    command.main()
                open_ckpt.assert_not_called()
            self.assertTrue(claim.exists())
            self.assertFalse(out.exists())

    def test_bad_selection_does_not_build_test(self):
        with TemporaryDirectory() as temp:
            out=Path(temp)/"result.json"
            report=Path(temp)/"train.json"
            report.write_bytes(b"{}")
            with patch.object(sys,"argv",["evaluate_ch23.py","--output",str(out),
                                          "--training-report",str(report)]), \
                 patch.object(command,"open_selected_checkpoint",side_effect=ValueError("invalid selection")), \
                 patch.object(command,"build_packed_dataset") as build:
                with self.assertRaisesRegex(ValueError,"invalid selection"):
                    command.main()
                build.assert_not_called()
            self.assertFalse(out.exists())
            self.assertFalse(out.with_name(out.name+".in_progress").exists())


if __name__=="__main__":
    unittest.main()
