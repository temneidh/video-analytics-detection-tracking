from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import evaluate_frame_detections
from src.evaluation import average_precision_at_iou, evaluate_video_against_ground_truth


class EvaluationTests(unittest.TestCase):
    def test_precision_recall_for_iou_matches(self) -> None:
        predictions = [(10, 10, 50, 50), (100, 100, 20, 20)]
        ground_truth = [(12, 12, 48, 48), (200, 200, 20, 20)]
        metrics = evaluate_frame_detections(predictions, ground_truth, iou_threshold=0.5)
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)

    def test_average_precision_for_ranked_predictions(self) -> None:
        predictions = [
            {"frame": 0, "x": 10, "y": 10, "w": 50, "h": 50, "confidence": 0.9},
            {"frame": 0, "x": 100, "y": 100, "w": 20, "h": 20, "confidence": 0.8},
        ]
        ground_truth = [{"frame": 0, "x": 12, "y": 12, "w": 48, "h": 48}]
        metrics = average_precision_at_iou(predictions, ground_truth)
        self.assertGreater(metrics["ap"], 0.9)
        self.assertEqual(metrics["recall"], 1.0)

    def test_video_csv_evaluation(self) -> None:
        tmp = ROOT / "outputs" / "test_eval_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        pred = tmp / "pred.csv"
        gt = tmp / "gt.csv"
        pred.write_text(
            "frame,track_id,class_name,confidence,x,y,w,h\n0,1,object,0.9,10,10,50,50\n0,2,object,0.8,100,100,20,20\n",
            encoding="utf-8",
        )
        gt.write_text(
            "scene,frame,track_id,class_id,class_name,x,y,w,h,occluded,truncated\nsample,0,1,2,car,12,12,48,48,0,0\nsample,0,2,0,person,200,200,20,20,0,0\n",
            encoding="utf-8",
        )
        metrics = evaluate_video_against_ground_truth(pred, gt)
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)


if __name__ == "__main__":
    unittest.main()
