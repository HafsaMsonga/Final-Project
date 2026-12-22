"""Tests of synthetic operational feasibility, not model approval."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dashboard'))
from route_planner import inputs,assign,audit_age
class TestRouteFeasibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data,cls.cap=inputs()
    def test_archived_comparison(self):
        s,t,selected=assign(self.data,self.cap)
        self.assertEqual((s['global_selected'],s['global_inactive'],s['global_overbooked'],s['global_closed_route_selected']),(85,61,22,8))
        self.assertEqual((s['route_selected'],s['route_inactive'],s['route_overbooked'],s['closed_route_cohort_n']),(85,58,0,128))
        self.assertAlmostEqual(audit_age(self.data,selected),.165237511909623)
        self.assertFalse(s['deployment_approved'])
    def test_outcomes_not_used_in_selection(self):
        _,_,a=assign(self.data,self.cap)
        _,_,b=assign(self.data.assign(y_true=1-self.data.y_true),self.cap)
        self.assertEqual(a.household_id.tolist(),b.household_id.tolist())
    def test_stress_closures_and_no_overbooking(self):
        open_routes=self.cap.loc[self.cap.available,'route_cluster'].tolist()
        s,g,_=assign(self.data,self.cap,open_routes[:1])
        self.assertEqual(s['total_slots'],80)
        self.assertTrue((g.route_selected<=g.visit_slots).all())
        s,g,_=assign(self.data,self.cap,open_routes)
        self.assertEqual(s['route_selected'],0)
        self.assertIsNone(s['route_precision'])
if __name__=='__main__':unittest.main()
