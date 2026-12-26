import os
import sys
import unittest
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from clariftiming.core import Solver, uniform  # noqa: E402


class TestClarificationTiming(unittest.TestCase):
    def test_ask_first_optimal_when_evidence_sure(self):
        # a=1, h=1/2: delaying only wastes searches on wrong readings
        for R in (2, 3, 4):
            s = uniform(R, F(1), F(1, 2))
            ts = [s.timing(t, 4) for t in range(5)]
            self.assertEqual(ts, sorted(ts, reverse=True))
            self.assertEqual(s.optimal(4), ts[0])

    def test_delay_wins_when_existence_uncertain(self):
        # a=1/2, h=1: checking first lets the question target readings
        # whose evidence actually exists
        s3 = uniform(3, F(1, 2), F(1))
        self.assertLess(s3.timing(0, 4), s3.timing(1, 4))
        s4 = uniform(4, F(1, 2), F(1))
        self.assertLess(s4.timing(0, 4), s4.timing(1, 4))
        self.assertLess(s4.timing(1, 4), s4.timing(2, 4))
        self.assertEqual(s4.optimal(4), s4.timing(2, 4))

    def test_no_reversal_for_two_or_many_readings(self):
        s2 = uniform(2, F(1, 2), F(1))
        self.assertEqual(len({s2.timing(t, 4) for t in range(5)}), 1)
        s6 = uniform(6, F(1, 2), F(1))
        self.assertEqual(s6.timing(0, 4), s6.optimal(4))

    def test_hazard_threshold(self):
        # a miss must be informative about existence for delay to pay
        low = uniform(4, F(1, 2), F(1, 2))
        self.assertEqual(low.timing(0, 6), low.optimal(6))
        high = uniform(4, F(1, 2), F(3, 4))
        self.assertLess(high.timing(0, 6), high.timing(2, 6))

    def test_yes_no_intent_ceiling(self):
        # one yes/no question caps P(selection = intent) at 2/R here
        s = uniform(4, F(1, 2), F(1))
        for t in range(5):
            self.assertEqual(s.timing_metrics(t, 4)[2], F(1, 2))

    def test_metrics_success_matches_timing(self):
        s = uniform(4, F(1, 2), F(1))
        for t in range(5):
            self.assertEqual(s.timing_metrics(t, 4)[0], s.timing(t, 4))

    def test_partition_beats_singleton_only_when_delaying(self):
        part = uniform(4, F(1, 2), F(1), mode="partition")
        sing = uniform(4, F(1, 2), F(1), mode="singleton")
        self.assertGreater(part.timing(0, 4), sing.timing(0, 4))
        self.assertEqual(part.optimal(4), sing.optimal(4))

    def test_open_question_ask_first(self):
        s = uniform(4, F(1), F(1, 2), mode="open")
        ts = [s.timing(t, 4) for t in range(5)]
        self.assertEqual(ts, sorted(ts, reverse=True))
        self.assertEqual(s.optimal(4), ts[0])

    def test_noise_kills_question(self):
        s = uniform(4, F(1, 2), F(1), eps=F(1, 2))
        self.assertEqual(s.optimal(4), s.never(4))
        s0 = uniform(4, F(1, 2), F(1))
        s1 = uniform(4, F(1, 2), F(1), eps=F(1, 4))
        self.assertLess(s1.optimal(4), s0.optimal(4))

    def test_question_cost_erases_delay_gain(self):
        s = uniform(4, F(1, 2), F(1))
        self.assertLess(s.timing(0, 4, cost=0), s.timing(2, 4, cost=0))
        self.assertEqual(s.timing(0, 4, cost=1), s.timing(2, 4, cost=1))

    def test_search_does_not_move_intent_posterior(self):
        # evidence independent of intent: find probabilities are the
        # same under every intent, so search outcomes say nothing
        # about which reading the user means
        s = Solver([F(1, 2), F(1, 4), F(1, 4)],
                   [F(1, 2), F(3, 4), F(1, 4)],
                   [F(1, 2), F(1), F(1, 4)])
        for i in range(3):
            for k in range(3):
                pj = s.find_probs(i, k)
                self.assertEqual(len(set(pj)), 1)

    def test_correlation_makes_search_informative(self):
        s = Solver([F(1, 3)] * 3, [F(1, 4)] * 3, [F(1)] * 3,
                   exist_self=F(1), exist_other=F(1, 4))
        pj = s.find_probs(0, 0)
        self.assertGreater(pj[0], pj[1])

    def test_greedy_counterexample(self):
        s = Solver([F(1, 2), F(1, 4), F(1, 4)],
                   [F(1, 2), F(1), F(1)],
                   [F(1, 4), F(1), F(1, 2)])
        self.assertLess(s.greedy_never(4), s.never(4))

    def test_adaptive_beats_fixed_timing(self):
        s = Solver([F(1, 3)] * 3, [F(1, 2)] * 3, [F(1), F(1, 2), F(1, 2)])
        self.assertGreater(s.optimal(4),
                           max(s.timing(t, 4) for t in range(5)))

    def test_free_question_never_hurts(self):
        for a, h in [(F(1), F(1, 2)), (F(1, 2), F(1)), (F(1, 4), F(3, 4))]:
            s = uniform(4, a, h)
            self.assertGreaterEqual(s.optimal(4), s.never(4))
            self.assertGreaterEqual(max(s.timing(t, 4) for t in range(5)),
                                    s.never(4))


if __name__ == "__main__":
    unittest.main()
