import unittest
from masce.audit import audit
from masce.evaluate import ocr,tasks,profile
from masce.routing import route
from masce.calibrate import fit
class Core(unittest.TestCase):
    def test_audit(self):
        a=audit(); self.assertTrue(a["partition_sums_match"]);self.assertTrue(a["column_sums_match"])
        for r in a["board_stage_sums"].values(): self.assertEqual(r["stage_sum_ms"],r["reported_ms"])
    def test_route(self):
        self.assertEqual(route(.1,.1,.1,[1,1,1],[1,2,3])["status"],"clarify")
        self.assertEqual(route(1,1,1,[1,1,1],[3,2,1])["tier"],1)
        self.assertEqual(route(.9,.9,None,[1,1,1],[3,2,1])["status"],"clarify")
    def test_ocr(self):
        self.assertEqual(ocr([{"reference":"abc","prediction":"abd"}])["cer"],1/3)
    def test_tasks(self):
        row={"task_id":"T","session_id":"S","completed":"1","navigation_applicable":"1","incorrect_navigation":"0","satisfaction":"4","overload_events":"2"}
        self.assertEqual(tasks([row])["completion_pct"],100)
    def test_profile(self):
        self.assertEqual(profile([{"device":"test","warmup":"0","end_to_end_ms":"4"}])["test"]["p95_ms"],4)
    def test_calibration(self):
        r=[dict(split="validation",reply_confidence=str(i),alignment=str(i),text_confidence=str(i),correct=str(i)) for i in (0,1)]
        self.assertEqual(len(fit(r,iterations=20)["weights"]),3)
if __name__=="__main__": unittest.main()
