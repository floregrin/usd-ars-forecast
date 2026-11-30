import unittest
import pandas as pd
from prospective import gate
class GateTests(unittest.TestCase):
    def rows(self,good=True):
        return [{"issued_at":str(pd.Timestamp("2020-01-01",tz="UTC")+pd.Timedelta(days=i)), "actual":100,"prediction":110+i%3,"challenger":101+i%2 if good else 120} for i in range(60)]
    def test_short(self):self.assertFalse(gate(self.rows()[:10],"1D")["ready"])
    def test_good(self):self.assertTrue(gate(self.rows(),"1D")["passed"])
    def test_bad(self):self.assertFalse(gate(self.rows(False),"1D")["passed"])
    def test_long(self):self.assertFalse(gate(self.rows(),"1Y")["ready"])
