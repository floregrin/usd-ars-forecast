import unittest
from agents.causal_calibration import causal_adjustments

class CausalTests(unittest.TestCase):
    def rows(self):
        return [{"actual_at":f"2025-01-{day:02d}T00:00:00+00:00",
                 "actual":120,"incumbent":110,"base":100,"raw_xgb":200} for day in range(1,5)]
    def test_unmatured_targets_cannot_change_calibration(self):
        rows=self.rows()
        args=("2025-02-01T00:00:00+00:00",100,110,200,.1)
        baseline=causal_adjustments(rows,*args)
        contaminated=rows+[dict(rows[0],actual_at=args[0],actual=1e6),
                           dict(rows[0],actual_at="2025-03-01T00:00:00+00:00",actual=1e6)]
        self.assertEqual(baseline,causal_adjustments(contaminated,*args))
        self.assertEqual(baseline["matured_n"],4)
        self.assertGreater(baseline["bias_corrected"],110)
        self.assertGreater(baseline["selected_weight"],.1)
    def test_fallback_with_insufficient_matured_results(self):
        r=causal_adjustments(self.rows()[:3],"2025-02-01T00:00:00+00:00",100,110,200,.1)
        self.assertEqual(r["bias_corrected"],110)
        self.assertEqual(r["causal_weight"],110)
    def test_bias_adjustment_is_capped(self):
        rows=[dict(r,actual=10000) for r in self.rows()]
        r=causal_adjustments(rows,"2025-02-01T00:00:00+00:00",100,110,200,.1)
        self.assertEqual(r["adjustment"],10)

if __name__=="__main__":unittest.main()
