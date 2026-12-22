"""Offline fault-injection tests: no API calls, secrets, or production writes."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from agents import llm_orchestrator as llm

class OutageTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        for key,value in {
            "ROOT":Path(self.folder.name),"CYCLES":[],"LOG":[],"FINGERPRINT":"same-data",
            "QUOTE_AT":None,"MODEL":"","CALLS":0,"REPAIR_CALLS":0,
        }.items():
            p=patch.object(llm,key,value);p.start();self.addCleanup(p.stop)
        p=patch.dict(os.environ,{"GEMINI_API_KEY":"not-a-real-key","GITHUB_RUN_ID":"test-run"})
        p.start();self.addCleanup(p.stop)

    def test_retryable_http(self):
        for code in llm.TRANSIENT_HTTP:
            with self.subTest(code=code), patch.object(llm,"urlopen",side_effect=HTTPError("provider",code,"",{},None)) as request, patch.object(llm.time,"sleep") as sleep:
                with self.assertRaises(llm.GeminiUnavailable):
                    llm.request_json("models")
                self.assertEqual(request.call_count,5)
                self.assertEqual(sleep.call_count,4)

    def test_nonretryable_http(self):
        for code in (400,401,403,404):
            with self.subTest(code=code),patch.object(llm,"urlopen",side_effect=HTTPError("provider",code,"",{},None)) as request:
                with self.assertRaisesRegex(RuntimeError,"non-retryable") as caught:
                    llm.request_json("models")
                self.assertNotIsInstance(caught.exception,llm.GeminiUnavailable)
                self.assertEqual(request.call_count,1)

    def test_transient_transport(self):
        with patch.object(llm,"urlopen",side_effect=URLError(TimeoutError())),patch.object(llm.time,"sleep"):
            with self.assertRaises(llm.GeminiUnavailable):
                llm.request_json("models")

    def test_missing_key_is_failure(self):
        with patch.dict(os.environ,{"GEMINI_API_KEY":""}),patch.object(llm,"urlopen") as request:
            with self.assertRaisesRegex(RuntimeError,"missing"):
                llm.request_json("models")
            request.assert_not_called()

    def test_outage_persists_completed_and_pending_cycles(self):
        llm.CYCLES.extend([{"cycle":0,"validation_status":"completed"},{"cycle":1,"validation_status":"pending"}])
        with patch.object(llm,"run",side_effect=llm.GeminiUnavailable("Gemini HTTP 503 after five attempts")),patch.object(llm.sys,"argv",["llm"]):
            llm.main()
        report=json.loads((llm.ROOT/"llm_latest.json").read_text())
        checkpoint=json.loads((llm.ROOT/"llm_checkpoint.json").read_text())
        self.assertEqual(report["status"],"deferred_provider_outage")
        self.assertEqual(report["completed_cycles"],1)
        self.assertEqual(checkpoint["cycles"],llm.CYCLES)

    def test_genuine_error_remains_fatal(self):
        with patch.object(llm,"run",side_effect=RuntimeError("quality gate")),patch.object(llm.sys,"argv",["llm"]):
            with self.assertRaisesRegex(RuntimeError,"quality gate"):
                llm.main()
        self.assertEqual(json.loads((llm.ROOT/"llm_latest.json").read_text())["status"],"failed")

    def test_checkpoint_recovery_requires_same_inputs_and_validated_cycle(self):
        recovery=llm.ROOT/"recovery";recovery.mkdir()
        path=recovery/"llm_checkpoint.json"
        cycle={"cycle":0,"validation_status":"completed","source_code":"candidate",
               "validation":{"methodology_consistent":True},"result":{"status":"completed","horizons":{"6M":{"n":3}}}}
        pending={**cycle,"cycle":1,"validation_status":"pending"}
        base={"fingerprint":"same-data","run_id":"test-run","cycles":[cycle,pending]}
        with patch("agents.register_candidate.register") as register:
            for override in ({"fingerprint":"different"},{"run_id":"other"}):
                path.write_text(json.dumps({**base,**override}))
                llm.recover_checkpoint()
                self.assertEqual(llm.CYCLES,[])
            register.assert_not_called()
            path.write_text(json.dumps(base))
            llm.recover_checkpoint()
            self.assertEqual(llm.CYCLES,[cycle])
            register.assert_called_once_with(cycle["source_code"],cycle["result"])

    def test_pending_checkpoint_requires_review_before_registration(self):
        recovery=llm.ROOT/"recovery";recovery.mkdir()
        pending={"cycle":0,"validation_status":"pending","source_code":"candidate","plan":{},
                 "methodology":"original","deviations":[],"verified_evidence":{"6M":{"n":3}},
                 "hypothesis_outcome":"not_preregistered","result":{"status":"completed","horizons":{"6M":{"n":3}}}}
        (recovery/"llm_checkpoint.json").write_text(json.dumps({"fingerprint":"same-data","run_id":"test-run","cycles":[pending]}))
        with patch("agents.register_candidate.register") as register:
            llm.recover_checkpoint()
            self.assertEqual(llm.CYCLES,[pending])
            register.assert_not_called()
            with patch.object(llm,"ask",side_effect=llm.GeminiUnavailable("outage")):
                with self.assertRaises(llm.GeminiUnavailable):llm.validate_cycle(llm.CYCLES[0])
            self.assertEqual(llm.CYCLES[0]["validation_status"],"pending")
            register.assert_not_called()
            with patch.object(llm,"ask",return_value={"methodology_consistent":True}):
                llm.validate_cycle(llm.CYCLES[0])
            register.assert_called_once()
            self.assertEqual(llm.CYCLES[0]["validation_status"],"completed")

    def test_third_cycle_context_compacts_duplicate_history(self):
        bulky={"description":"é"*800,"details":["x"*800]*12}
        prior=[{"cycle":i,"plan":{"hypothesis":"test","primary_test":{"horizon":"6M","min_mae_gain":0.05}},
                "validation":{"methodology_consistent":True,"prose":bulky},"result":{"status":"completed"},
                "verified_evidence":{"6M":{"n":24,"mae_gain":0.12}}} for i in range(2)]
        context={"data":{"deterministic_gate":"passed"},"boundary":{"6M":{"bias":-50}},
                 "feedback":bulky,"previous":bulky,"prior_cycles":prior,"memory":{"recent_runs":[bulky]*5}}
        payload=llm.bounded_payload("quantitative_researcher",context,"prompt")
        self.assertLess(len(json.dumps(payload).encode())+6,llm.MAX_INPUT_BYTES)
        self.assertEqual(payload["prior_cycles"][1]["verified_evidence"]["6M"]["mae_gain"],0.12)
        self.assertEqual(payload["boundary"]["6M"]["bias"],-50)
        self.assertEqual(payload["data"]["deterministic_gate"],"passed")

    def test_validator_preserves_full_code_and_evidence(self):
        source="# "+"x"*12000
        evidence={"6M":{"n":24,"mae_gain":0.1,"ci95":None}}
        raw={"source_code":source,"verified_evidence":evidence,"deviations":["constraint"],
             "methodology":"method","hypothesis_outcome":"exploratory_threshold_met"}
        payload=llm.bounded_payload("model_validator",raw,"prompt")
        for key in raw:self.assertEqual(payload[key],raw[key])
        with self.assertRaisesRegex(RuntimeError,"Source exceeds"):
            llm.bounded_payload("model_validator",{**raw,"source_code":"x"*16001},"prompt")

if __name__=="__main__":
    unittest.main()
