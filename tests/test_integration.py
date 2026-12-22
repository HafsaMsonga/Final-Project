import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'monitoring'))
from check import baseline,audit,lineage
class Integration(unittest.TestCase):
    def test_lineage(self):
        a=lineage();self.assertTrue(a['training_matches_manifest']);self.assertTrue(a['model_identical'])
    def test_capacity(self):
        b,_=audit(baseline());self.assertEqual(b['rows'],743);self.assertEqual(b['inactive_found'],61);self.assertAlmostEqual(b['precision_at_k'],61/85)
    def test_fairness_gate(self):
        b,_=audit(baseline());self.assertAlmostEqual(b['age_band']['fnr_gap'],.105757452,places=7);self.assertTrue(b['age_band']['review']);self.assertFalse(b['deployment_approved'])
if __name__=='__main__':unittest.main()
