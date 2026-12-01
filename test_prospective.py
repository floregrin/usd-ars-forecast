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

class PluginTests(unittest.TestCase):
    def test_unknown_algorithm(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import model_engine
        source=b"API_VERSION=1\ndef predict(train,t,base,target,params):\n    assert (train.end<=t).all()\n    return base*params['factor']\n"
        digest=hashlib.sha256(source).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            folder=root/"research"/"models"
            folder.mkdir(parents=True)
            (folder/(digest+".py")).write_bytes(source)
            t=pd.Timestamp("2026-01-01",tz="UTC")
            pairs=pd.DataFrame({"end":[t,t+pd.Timedelta(days=1)]})
            spec={"method":"plugin","sha256":digest,"params":{"factor":1.03}}
            with patch.object(model_engine,"__file__",str(root/"model_engine.py")):
                self.assertAlmostEqual(model_engine.predict(spec,pairs,t,100,t),103)
                (folder/(digest+".py")).write_bytes(source+b"# modified")
                with self.assertRaises(ValueError):
                    model_engine.predict(spec,pairs,t,100,t)
