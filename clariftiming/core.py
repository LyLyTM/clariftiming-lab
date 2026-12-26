"""Exact model of clarification timing under a fixed search budget.

Inspired by the abstract of "Clarification Timing under a Fixed Search
Budget" (Zhimei Chen, Mu Chen, arXiv:2612.41080).  This lab does not
reproduce the authors' experiment; it formalises the decision problem
and solves it exactly with ``Fraction`` arithmetic (no Monte Carlo).

Model
-----
- ``R`` readings of an ambiguous request; the hidden intent is reading
  ``j`` with prior weight ``prior[j]``.
- Reading ``i`` has retrievable evidence with probability ``exist[i]``
  (independent of intent, unless ``exist_self``/``exist_other`` are
  given: then evidence for the intended reading exists with probability
  ``exist_self`` and for other readings with ``exist_other``).
- A search targeted at reading ``i`` finds its evidence with
  probability ``hazard[i]`` per attempt if the evidence exists and has
  not been found yet.  A failed search updates the posterior that the
  evidence exists at all.
- The agent has ``B`` searches and may ask one clarifying question:
  a yes/no question about a subset of readings (``mode="partition"``),
  about a single reading (``mode="singleton"``), or an open question
  that reveals the intent (``mode="open"``).  The answer is wrong with
  probability ``eps`` (yes/no modes).  Asking may cost searches.
- Success = the final selection is the true intent AND its evidence
  was found.  The final selection maximises ``w[i]`` over readings
  whose evidence was found.

Policies
--------
- ``optimal(B)``: exact DP over (intent posterior, found mask,
  failed attempts per reading, searches left, asked?) choosing
  search / ask / stop adaptively.
- ``timing(t, B)``: ``t`` greedy searches (largest ``w[i] * P(find i)``
  first), then ask with the best question for the reached state, then
  DP-optimal search.  This mirrors a protocol that slides one question
  along a fixed budget.
- ``never(B)``: DP-optimal search without asking.
- ``greedy_never(B)``: greedy search allocation, never ask.
"""

from fractions import Fraction
from functools import lru_cache

F = Fraction


def _fracs(xs):
    return tuple(F(x) for x in xs)


class Solver:
    def __init__(self, prior, exist, hazard, eps=F(0), mode="partition",
                 exist_self=None, exist_other=None):
        self.prior = _fracs(prior)
        self.R = len(self.prior)
        assert sum(self.prior) == 1 and all(p > 0 for p in self.prior)
        self.exist = _fracs(exist)
        self.hazard = _fracs(hazard)
        assert len(self.exist) == self.R and len(self.hazard) == self.R
        assert all(0 <= a <= 1 for a in self.exist)
        assert all(0 < h <= 1 for h in self.hazard)
        self.eps = F(eps)
        assert 0 <= self.eps <= F(1, 2)
        assert mode in ("partition", "singleton", "open")
        self.mode = mode
        self.corr = exist_self is not None
        if self.corr:
            assert exist_other is not None
            self.exist_self = F(exist_self)
            self.exist_other = F(exist_other)
        if mode == "singleton":
            self.questions = [1 << i for i in range(self.R)]
        elif mode == "partition":
            # canonical subsets containing reading 0 (S and complement
            # are the same yes/no question)
            self.questions = [m for m in range(1, (1 << self.R) - 1) if m & 1]
        else:
            self.questions = []
        self._V = lru_cache(maxsize=None)(self._value)
        self._ask = lru_cache(maxsize=None)(self._ask_value)

    # -- evidence mechanics -------------------------------------------
    def _exist_prob(self, i, intent):
        if self.corr:
            return self.exist_self if i == intent else self.exist_other
        return self.exist[i]

    def find_probs(self, i, failures):
        """P(next search on i finds evidence | intent=j, `failures`
        previous failed searches on i), for each intent j."""
        h = self.hazard[i]
        out = []
        for j in range(self.R):
            a = self._exist_prob(i, j)
            if a == 0:
                out.append(F(0))
            elif a == 1:
                out.append(h)
            else:
                miss = (1 - h) ** failures
                post = a * miss / (a * miss + (1 - a))
                out.append(post * h)
        return tuple(out)

    def _norm_attempts(self, attempts):
        # Attempts only matter through the existence posterior: cap the
        # state when they cannot change anything any more.
        out = []
        for i, k in enumerate(attempts):
            if not self.corr and self.exist[i] == 1:
                out.append(0)
            elif self.hazard[i] == 1:
                out.append(min(k, 1))
            else:
                out.append(k)
        return tuple(out)

    # -- DP ------------------------------------------------------------
    def _stop_value(self, w, found):
        return max((w[i] if (found >> i) & 1 else F(0))
                   for i in range(self.R))

    def _search_value(self, w, found, attempts, left, asked, i):
        pj = self.find_probs(i, attempts[i])
        p = sum(w[j] * pj[j] for j in range(self.R))
        if p == 0:
            return None
        val = F(0)
        if p > 0:
            w_hit = tuple(w[j] * pj[j] / p for j in range(self.R))
            val += p * self._V(w_hit, found | (1 << i), attempts,
                                left - 1, asked)
        if p < 1:
            att = list(attempts)
            att[i] += 1
            w_miss = tuple(w[j] * (1 - pj[j]) / (1 - p)
                           for j in range(self.R))
            val += (1 - p) * self._V(w_miss, found,
                                      self._norm_attempts(tuple(att)),
                                      left - 1, asked)
        return val

    def _ask_value(self, w, found, attempts, left):
        """Value of asking the best question now (searches unchanged)."""
        if self.mode == "open":
            return sum(
                w[j] * self._V(tuple(F(1) if k == j else F(0)
                                      for k in range(self.R)),
                               found, attempts, left, True)
                for j in range(self.R))
        best = F(-1)
        for S in self.questions:
            val = F(0)
            for ans in (True, False):
                pw = tuple(
                    w[j] * ((1 - self.eps) if ((S >> j) & 1) == ans
                            else self.eps)
                    for j in range(self.R))
                tot = sum(pw)
                if tot:
                    val += tot * self._V(
                        tuple(x / tot for x in pw), found, attempts,
                        left, True)
            if val > best:
                best = val
        return best

    def _value(self, w, found, attempts, left, asked):
        best = self._stop_value(w, found)
        if left == 0:
            return best
        for i in range(self.R):
            if (found >> i) & 1:
                continue
            val = self._search_value(w, found, attempts, left, asked, i)
            if val is not None and val > best:
                best = val
        if not asked:
            val = self._ask(w, found, attempts, left)
            if val > best:
                best = val
        return best

    # -- public policy values ------------------------------------------
    def _initial(self):
        return self.prior, 0, tuple([0] * self.R)

    def optimal(self, B):
        w, found, att = self._initial()
        return self._V(w, found, att, B, False)

    def never(self, B):
        w, found, att = self._initial()
        return self._V(w, found, att, B, True)

    def ask_first(self, B):
        w, found, att = self._initial()
        return self._ask(w, found, att, B)

    def timing(self, t, B, cost=0):
        """t greedy searches, ask (paying `cost` searches), then
        DP-optimal search with what remains."""
        assert 0 <= t and t + cost <= B
        w, found, att = self._initial()
        return self._timing(w, found, att, B, t, cost)

    @lru_cache(maxsize=None)
    def _timing(self, w, found, attempts, left, pre_left, cost):
        if pre_left == 0:
            return self._ask(w, found, attempts, left - cost)
        i = self._greedy_pick(w, found, attempts)
        if i is None:
            return self._ask(w, found, attempts, left - cost)
        pj = self.find_probs(i, attempts[i])
        p = sum(w[j] * pj[j] for j in range(self.R))
        val = F(0)
        if p > 0:
            w_hit = tuple(w[j] * pj[j] / p for j in range(self.R))
            val += p * self._timing(w_hit, found | (1 << i), attempts,
                                     left - 1, pre_left - 1, cost)
        if p < 1:
            att = list(attempts)
            att[i] += 1
            w_miss = tuple(w[j] * (1 - pj[j]) / (1 - p)
                           for j in range(self.R))
            val += (1 - p) * self._timing(
                w_miss, found, self._norm_attempts(tuple(att)),
                left - 1, pre_left - 1, cost)
        return val

    def _greedy_pick(self, w, found, attempts):
        best_i, best_gain = None, F(0)
        for i in range(self.R):
            if (found >> i) & 1:
                continue
            pj = self.find_probs(i, attempts[i])
            gain = w[i] * sum(w[j] * pj[j] for j in range(self.R))
            if gain > best_gain:
                best_i, best_gain = i, gain
        return best_i

    def greedy_never(self, B):
        w, found, att = self._initial()
        return self._greedy(w, found, att, B)

    @lru_cache(maxsize=None)
    def _greedy(self, w, found, attempts, left):
        if left == 0:
            return self._stop_value(w, found)
        i = self._greedy_pick(w, found, attempts)
        if i is None:
            return self._stop_value(w, found)
        pj = self.find_probs(i, attempts[i])
        p = sum(w[j] * pj[j] for j in range(self.R))
        val = F(0)
        if p > 0:
            w_hit = tuple(w[j] * pj[j] / p for j in range(self.R))
            val += p * self._greedy(w_hit, found | (1 << i), attempts,
                                     left - 1)
        if p < 1:
            att = list(attempts)
            att[i] += 1
            w_miss = tuple(w[j] * (1 - pj[j]) / (1 - p)
                           for j in range(self.R))
            val += (1 - p) * self._greedy(
                w_miss, found, self._norm_attempts(tuple(att)), left - 1)
        return val

    # -- metric decomposition under the timing policy -------------------
    def timing_metrics(self, t, B, cost=0):
        """(success, P(evidence of true intent found),
        P(final selection = true intent)) under timing(t, B)."""
        assert 0 <= t and t + cost <= B
        w, found, att = self._initial()
        return self._metrics_pre(w, found, att, B, t, cost)

    @lru_cache(maxsize=None)
    def _metrics_pre(self, w, found, attempts, left, pre_left, cost):
        if pre_left == 0:
            return self._metrics_ask(w, found, attempts, left - cost)
        i = self._greedy_pick(w, found, attempts)
        if i is None:
            return self._metrics_ask(w, found, attempts, left - cost)
        return self._metrics_search(w, found, attempts, left, i,
                                     lambda w2, f2, a2: self._metrics_pre(
                                         w2, f2, a2, left - 1,
                                         pre_left - 1, cost))

    @lru_cache(maxsize=None)
    def _metrics_ask(self, w, found, attempts, left):
        # best question by success value, then follow DP-optimal search
        if self.mode == "open":
            total = [F(0)] * 3
            for j in range(self.R):
                if w[j] == 0:
                    continue
                wj = tuple(F(1) if k == j else F(0) for k in range(self.R))
                m = self._metrics_post(wj, found, attempts, left)
                for k in range(3):
                    total[k] += w[j] * m[k]
            return tuple(total)
        best_val, best_metrics = None, None
        for S in self.questions:
            val, metrics = F(0), [F(0)] * 3
            for ans in (True, False):
                pw = tuple(
                    w[j] * ((1 - self.eps) if ((S >> j) & 1) == ans
                            else self.eps)
                    for j in range(self.R))
                tot = sum(pw)
                if not tot:
                    continue
                w2 = tuple(x / tot for x in pw)
                val += tot * self._V(w2, found, attempts, left, True)
                m = self._metrics_post(w2, found, attempts, left)
                for k in range(3):
                    metrics[k] += tot * m[k]
            if best_val is None or val > best_val:
                best_val, best_metrics = val, tuple(metrics)
        return best_metrics

    @lru_cache(maxsize=None)
    def _metrics_post(self, w, found, attempts, left):
        """Follow the DP-optimal post-question policy (stop/search)."""
        best_val = self._stop_value(w, found)
        best_i = None
        if left > 0:
            for i in range(self.R):
                if (found >> i) & 1:
                    continue
                val = self._search_value(w, found, attempts, left, True, i)
                if val is not None and val > best_val:
                    best_val, best_i = val, i
        if best_i is None:
            return self._terminal_metrics(w, found)
        return self._metrics_search(
            w, found, attempts, left, best_i,
            lambda w2, f2, a2: self._metrics_post(w2, f2, a2, left - 1))

    def _metrics_search(self, w, found, attempts, left, i, cont):
        pj = self.find_probs(i, attempts[i])
        p = sum(w[j] * pj[j] for j in range(self.R))
        total = [F(0)] * 3
        if p > 0:
            w_hit = tuple(w[j] * pj[j] / p for j in range(self.R))
            m = cont(w_hit, found | (1 << i), attempts)
            for k in range(3):
                total[k] += p * m[k]
        if p < 1:
            att = list(attempts)
            att[i] += 1
            w_miss = tuple(w[j] * (1 - pj[j]) / (1 - p)
                           for j in range(self.R))
            m = cont(w_miss, found, self._norm_attempts(tuple(att)))
            for k in range(3):
                total[k] += (1 - p) * m[k]
        return tuple(total)

    def _terminal_metrics(self, w, found):
        guess = max(range(self.R),
                    key=lambda i: (w[i] if (found >> i) & 1 else F(0), -i))
        if not (found >> guess) & 1 or w[guess] == 0:
            guess = max(range(self.R), key=lambda i: (w[i], -i))
        success = w[guess] if (found >> guess) & 1 else F(0)
        evidence = sum(w[i] for i in range(self.R) if (found >> i) & 1)
        return success, evidence, w[guess]


def uniform(R, exist, hazard, **kw):
    return Solver([F(1, R)] * R, [exist] * R, [hazard] * R, **kw)
