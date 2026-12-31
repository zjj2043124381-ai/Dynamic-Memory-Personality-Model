import unittest
from dmpm.value_labels import make_label, validate_label_rows, brier, ece

class ValueLabelTests(unittest.TestCase):
    def test_labels_and_calibration(self):
        label=make_label(utility_read=3,utility_skip=1,utility_keep=2,
                         utility_omit=-1,utility_restore=0,service_ok=True)
        self.assertEqual((label.delta_v,label.damage_omit,label.damage_restore,label.service),(2,3,1,1))
        validate_label_rows((dict(person_id="p",event_root="e",decision_ts=1,label_end=2,
                                  label_status="paired_future",delta_v=2,damage_omit=3,
                                  damage_restore=1,service=1),))
        self.assertAlmostEqual(brier((.2,.8),(0,1)),.04)
        self.assertGreaterEqual(ece((.2,.8),(0,1)),0)
    def test_future_and_negative_damage_rejected(self):
        row=dict(person_id="p",event_root="e",decision_ts=2,label_end=2,
                 label_status="paired_future",delta_v=0,damage_omit=-1,
                 damage_restore=0,service=1)
        with self.assertRaises(ValueError): validate_label_rows((row,))
if __name__=="__main__": unittest.main()
