import unittest
from datetime import datetime,timedelta,timezone
from agents.scientific_metrics import paired_metrics
class TestMetrics(unittest.TestCase):
    def test_overlap(self):
        start=datetime(2020,1,1,tzinfo=timezone.utc)
        rows=[dict(origin=(start+timedelta(days=i)).isoformat(),actual_at=(start+timedelta(days=i+365)).isoformat(),actual=10,incumbent=12,prediction=11) for i in range(24)]
        result=paired_metrics(rows)
        self.assertEqual(result["nonoverlap_n"],1)
        self.assertEqual(result["mean_loss_gain"],1)
        self.assertIsNone(result["ci95"])
    def test_empty(self):
        self.assertEqual(paired_metrics([]),{"n":0})
if __name__=="__main__":unittest.main()
