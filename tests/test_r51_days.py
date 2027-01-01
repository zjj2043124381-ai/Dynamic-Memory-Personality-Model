"""Grouped R51 bootstrap checks, without learner histories."""
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch


@skipUnless(find_spec('numpy'), 'day bootstrap requires NumPy')
class DayTests(TestCase):
    def setUp(self):
        from research.round49 import risk
        self.risk = risk
        self.loss = dict(a=[.75,.25,.625,.375,.875,.125], b=[.5]*6)
        self.days = [8,8,10,10,11,11]
        self.banks = list('ABABAB')
        self.contrasts = [('a','b')]

    def test_shared_day_is_opt_in_and_preserves_cancellation(self):
        args = (self.loss, self.days, self.banks, self.contrasts)
        with self.assertRaises(ValueError):
            self.risk.assess(*args)
        with self.assertRaises(ValueError):
            self.risk.assess(*args, shared_days=False)
        # Three independent units, never six. Each same-day pair cancels.
        with patch.object(self.risk, '_resamples', wraps=self.risk._resamples) as draws:
            result = self.risk.assess(*args, draws=100, seed=51001, shared_days=True)['a-b']
            draws.assert_called_once_with(3, 100, 51001)
        self.assertEqual(result['bank_means'], dict(A=.25, B=-.25))
        # The original conservative ceiling for a zero-variance contrast.
        self.assertEqual(result['mean'], dict(estimate=0., upper=1.))
        self.assertEqual(result['incidence'], dict(estimate=.5, upper=1.))
        separate = self.risk.assess(self.loss, list(range(6)), self.banks,
                                    self.contrasts, draws=100, seed=51001)['a-b']
        self.assertLess(separate['mean']['upper'], 1.)

    def test_unbalanced_days_still_give_equal_weight_per_account(self):
        # Day means .1875 and -.09375. The six equally weighted accounts cancel.
        days = [8,8,10,10,10,10]
        scores = dict(a=[.75,.625,.25,.375,.875,.125], b=[.5]*6)
        out = self.risk.assess(scores, days, self.banks, self.contrasts,
                               draws=20, seed=51001, shared_days=True)['a-b']
        self.assertEqual(out['mean']['estimate'], 0.)
        self.assertEqual(out['paired']['estimate'], .375)
        self.assertEqual(out['tail']['estimate'], .375)

    def test_shared_ids_do_not_remove_other_validation(self):
        for blocks, banks, flag in [([8]*6, self.banks, True), (self.days, ['A']*6, True),
                                   (self.days, self.banks[:-1], True),
                                   ([.5]*6, self.banks, True),
                                   (self.days, self.banks, 1), (self.days, self.banks, 'yes')]:
            with self.assertRaises(ValueError):
                self.risk.assess(self.loss, blocks, banks, self.contrasts,
                                 draws=20, shared_days=flag)
        with self.assertRaises(ValueError):
            self.risk.assess(dict(a=[2.]*6,b=[.25]*6), self.days, self.banks,
                             self.contrasts, draws=20, shared_days=True)
