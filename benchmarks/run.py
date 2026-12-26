"""Benchmark tables for clariftiming-lab (exact Fraction arithmetic)."""

import itertools
import os
import sys
import time
from collections import Counter
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from clariftiming.core import Solver, uniform  # noqa: E402


def fmt(x):
    return f"{float(x):.4f}"


def timing_row(label, solver, B, cost=0):
    ts = [solver.timing(t, B, cost=cost) for t in range(B - cost + 1)]
    print(f"  {label:<34} never={fmt(solver.never(B))} "
          f"opt={fmt(solver.optimal(B))} t=" +
          " ".join(fmt(x) for x in ts))


def main():
    t0 = time.time()
    print("== 1. Evidence surely exists (a=1), repeatable search h=1/2 ==")
    for R in (2, 3, 4, 6):
        timing_row(f"R={R} B=4", uniform(R, F(1), F(1, 2)), 4)
    for R in (3, 4):
        timing_row(f"R={R} B=8", uniform(R, F(1), F(1, 2)), 8)

    print("== 2. Evidence may not exist (a=1/2), one check reveals it (h=1) ==")
    for R in (2, 3, 4, 6):
        timing_row(f"R={R} B=4", uniform(R, F(1, 2), F(1)), 4)
    for R in (3, 4):
        timing_row(f"R={R} B=8", uniform(R, F(1, 2), F(1)), 8)

    print("== 3. Existence probability sweep (R=4 B=4 h=1) ==")
    for a in (F(1, 8), F(1, 4), F(3, 8), F(1, 2), F(5, 8), F(3, 4),
              F(7, 8), F(1)):
        timing_row(f"a={float(a):.3f}", uniform(4, a, F(1)), 4)

    print("== 4. Hazard sweep (R=4 B=6 a=1/2): how informative is a miss? ==")
    for h in (F(1, 4), F(1, 2), F(3, 4), F(1)):
        timing_row(f"h={float(h):.2f}", uniform(4, F(1, 2), h), 6)

    print("== 5. Prior skew (R=4 B=4 a=1/2 h=1) ==")
    priors = [("uniform", [F(1, 4)] * 4),
              ("top=1/2", [F(1, 2), F(1, 6), F(1, 6), F(1, 6)]),
              ("top=3/4", [F(3, 4), F(1, 12), F(1, 12), F(1, 12)]),
              ("graded", [F(2, 5), F(3, 10), F(1, 5), F(1, 10)])]
    for name, p in priors:
        timing_row(name, Solver(p, [F(1, 2)] * 4, [F(1)] * 4), 4)

    print("== 6. Question form (R=4 B=4) ==")
    for a, h in [(F(1), F(1, 2)), (F(1, 2), F(1))]:
        for mode in ("singleton", "partition", "open"):
            timing_row(f"{mode} a={float(a)} h={float(h)}",
                       uniform(4, a, h, mode=mode), 4)

    print("== 7. Noisy answers (R=4 B=4 a=1/2 h=1) ==")
    for eps in (F(0), F(1, 8), F(1, 4), F(3, 8), F(1, 2)):
        timing_row(f"eps={float(eps):.3f}",
                   uniform(4, F(1, 2), F(1), eps=eps), 4)

    print("== 8. Question costs searches (R=4 B=4) ==")
    for a, h in [(F(1, 2), F(1)), (F(1), F(1, 2))]:
        s = uniform(4, a, h)
        for c in (0, 1, 2):
            timing_row(f"a={float(a)} h={float(h)} cost={c}", s, 4, cost=c)

    print("== 9. Decomposition: success / evidence found / intent correct ==")
    for a, h in [(F(1, 2), F(1)), (F(1), F(1, 2))]:
        s = uniform(4, a, h)
        for t in range(5):
            m = s.timing_metrics(t, 4)
            print(f"  a={float(a)} h={float(h)} t={t} success={fmt(m[0])} "
                  f"evidence={fmt(m[1])} intent={fmt(m[2])}")

    print("== 10. Intent-evidence correlation + censuses ==")
    for selfp in (F(1, 4), F(1, 2), F(3, 4), F(1)):
        s = Solver([F(1, 3)] * 3, [F(1, 4)] * 3, [F(1)] * 3,
                   exist_self=selfp, exist_other=F(1, 4))
        timing_row(f"R=3 exist_self={float(selfp)} other=1/4", s, 4)

    # regime census: where is delaying strictly best?
    cnt, cells = Counter(), 0
    for R in (3, 4):
        for a in (F(1, 4), F(1, 2), F(3, 4), F(1)):
            for h in (F(1, 4), F(1, 2), F(3, 4), F(1)):
                for p in ([F(1, R)] * R,
                          [F(1, 2)] + [F(1, 2 * (R - 1))] * (R - 1)):
                    s = Solver(p, [a] * R, [h] * R)
                    cells += 1
                    ts = [s.timing(t, 4) for t in range(5)]
                    bt = max(range(5), key=lambda t: ts[t])
                    if s.never(4) >= max(ts):
                        cnt["never>=best ask"] += 1
                    elif bt == 0:
                        cnt["ask-first unique best"] += 1
                    elif ts[0] == max(ts):
                        cnt["delay tied with ask-first"] += 1
                    else:
                        cnt["delay strict best"] += 1
    print(f"  regime census {cells} cells: {dict(cnt)}")

    # greedy search allocation vs DP (never ask), heterogeneous R=3
    vals = [F(1, 4), F(1, 2), F(1)]
    n = bad = 0
    worst = None
    for p in ([F(1, 3)] * 3, [F(1, 2), F(1, 4), F(1, 4)]):
        for ex in itertools.product(vals, repeat=3):
            for hz in itertools.product(vals, repeat=3):
                s = Solver(p, list(ex), list(hz))
                n += 1
                g, d = s.greedy_never(4), s.never(4)
                if d > g:
                    bad += 1
                    if worst is None or d - g > worst[0]:
                        worst = (d - g, p, ex, hz, g, d)
    print(f"  greedy-vs-DP census {n} cells: greedy suboptimal {bad}, "
          f"worst gap {fmt(worst[0])} prior={[str(x) for x in worst[1]]} "
          f"exist={[str(x) for x in worst[2]]} "
          f"hazard={[str(x) for x in worst[3]]} "
          f"greedy={fmt(worst[4])} dp={fmt(worst[5])}")

    # adaptive DP vs best fixed timing, heterogeneous R=3
    n = gap_cells = 0
    worst = None
    for ex in itertools.product(vals, repeat=3):
        for hz in itertools.product([F(1, 2), F(1)], repeat=3):
            s = Solver([F(1, 3)] * 3, list(ex), list(hz))
            n += 1
            opt = s.optimal(4)
            bt = max(s.timing(t, 4) for t in range(5))
            if opt > bt:
                gap_cells += 1
                if worst is None or opt - bt > worst[0]:
                    worst = (opt - bt, ex, hz, bt, opt)
    print(f"  adaptive-vs-fixed-timing census {n} cells: DP strictly "
          f"better {gap_cells}, worst gap {fmt(worst[0])} "
          f"exist={[str(x) for x in worst[1]]} "
          f"hazard={[str(x) for x in worst[2]]} "
          f"best timing={fmt(worst[3])} opt={fmt(worst[4])}")

    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
