"""Paired analysis on fixed schedules. Compare layered witnesses by direction."""

from contextlib import closing
from itertools import permutations

from .study import ROUTES, USERS, connect, run


def paired():
    """Uniformly assign one bad edge; clustered witness errs on every fourth case.

    A latent state elicits a stale response on exactly one route. Coupling it
    to a clustered failure is unidentifiable from the marginal failure rates.
    Report every choice of the route in which both rules fail concurrently.
    """
    output = {}
    with closing(connect()) as db:
        for group in ("all", "forced_A"):
            rows = {}
            for order in permutations(USERS):
                if group == "forced_A" and order[0] != "A":
                    continue
                for schedule in permutations(ROUTES):
                    def losses(mode):
                        return tuple(map(sum, zip(*run(db, order, schedule, mode))))
                    fresh, stale = losses("fresh"), losses("same_source")
                    spread = {edge: losses("fault_" + edge) for edge in ROUTES}
                    for joint in ROUTES:
                        row = rows.setdefault(joint, dict(n=0, worse=0, better=0, unchanged=0,
                                                          sum_diff=0, positive=0, peak=0,
                                                          worst=0))
                        for edge in ROUTES:
                            left = stale if joint == edge else fresh
                            diffs = [u-v for u, v in zip(left, spread[edge], strict=True)]
                            row["n"] += 1
                            row["worse"] += sum(d > 0 for d in diffs)
                            row["better"] += sum(d < 0 for d in diffs)
                            row["unchanged"] += diffs.count(0)
                            row["sum_diff"] += sum(diffs)
                            row["positive"] += sum(max(d, 0) for d in diffs)
                            row["peak"] += max(0, max(diffs))
                            row["worst"] = max(row["worst"], max(diffs))
            output[group] = rows
    return output


if __name__ == "__main__":
    import json
    print(json.dumps(paired(), sort_keys=True))
