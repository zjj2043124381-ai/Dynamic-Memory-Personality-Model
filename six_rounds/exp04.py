"""Exhaustive serializations of a synthetic DAG with a delayed cache fill."""

from itertools import permutations


# Topological order. A shared input reaches the proxy through two branches.
PARENTS = {
    "retrieval_index": ("A", "B"),
    "derived_summary": ("retrieval_index", "C"),
    "tool_trace": ("retrieval_index", "N"),
    "parameter_proxy": ("derived_summary", "tool_trace", "D"),
    "independent": ("D",),
}
EVENTS = ("-A1", "-B1", "-C1", "+A2", "+N1", "capture", "publish")
POLICIES = ("append_only", "direct_only", "blanket_drop", "blind_fill", "versioned_cascade")
EMPTY = frozenset()


def schedules():
    for order in permutations(EVENTS):
        if order.index("capture") < order.index("publish"):
            yield order


def rebuild(prefix):
    """Independent oracle: replay source history and use flattened recipes."""
    live = {"A1", "B1", "C1", "D1"}
    for event in prefix:
        if event[0] == "-":
            live.discard(event[1:])
        elif event[0] == "+":
            if event == "+A2":
                live.discard("A1")
            live.add(event[1:])
    recipes = {
        "retrieval_index": "AB",
        "derived_summary": "ABC",
        "tool_trace": "ABN",
        "parameter_proxy": "ABCDN",
        "independent": "D",
    }
    return {key: frozenset(t for t in live if t[0] in ids) for key, ids in recipes.items()}


class Store:
    """One active version per source. Each payload is a set of contributions."""

    def __init__(self, policy):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.policy = policy
        self.values = {k: frozenset({k + "1"}) for k in "ABCD"}
        self.values["N"] = EMPTY
        for k, parents in PARENTS.items():
            self.values[k] = self.merge(parents)
        self.generation = dict.fromkeys(PARENTS, 0)
        self.cache = {}
        self.rebuilt = self.rejected = 0

    def merge(self, parents):
        return EMPTY.union(*(self.values[k] for k in parents))

    def step(self, event):
        if event == "capture":
            self.pending = {k: (self.generation[k], self.values[k]) for k in PARENTS}
            return
        if event == "publish":
            for k, (stamp, value) in self.pending.items():
                if stamp == self.generation[k] or self.policy == "blind_fill":
                    self.cache[k] = value
                else:
                    self.rejected += 1
            return

        source, token = event[1], event[1:]
        revoke = event[0] == "-"
        if revoke and (self.policy == "append_only" or token not in self.values[source]):
            return
        self.values[source] = EMPTY if revoke else frozenset({token})
        dirty = {source}
        for key, parents in PARENTS.items():
            if not dirty.intersection(parents):
                continue
            if revoke and self.policy == "direct_only" and source not in parents:
                continue
            if revoke and self.policy == "blanket_drop":
                self.values[key] = EMPTY
            else:
                self.values[key] = self.merge(parents)
                self.rebuilt += 1
            dirty.add(key)
            self.generation[key] += 1
            self.cache.pop(key, None)

    def read(self, key):
        return self.cache.setdefault(key, self.values[key])


def run():
    reports = {p: dict(material_errors=0, read_errors=0, revoked_reads=0,
                       missing_live_reads=0, independent_errors=0, new_write_errors=0,
                       failed_orders=0, recomputations=0, rejected_fills=0,
                       counterexample=None) for p in POLICIES}
    orders = new_reads = stale_opportunities = 0
    for order in schedules():
        orders += 1
        stores = [(Store(p), reports[p]) for p in POLICIES]
        failed = set()
        revoked = set()
        for i, event in enumerate(order, 1):
            prefix = order[:i]
            if event.startswith("-"):
                revoked.add(event[1:])
            truth = rebuild(prefix)
            new_reads += sum("N1" in v for v in truth.values())
            if event == "capture":
                snapshot = truth
            if event == "publish":
                stale_opportunities += sum(snapshot[k] != v for k, v in truth.items())
            for store, stats in stores:
                store.step(event)
                for key, expected in truth.items():
                    actual = store.read(key)
                    if store.values[key] != expected:
                        stats["material_errors"] += 1
                        failed.add(store.policy)
                    if actual == expected:
                        continue
                    failed.add(store.policy)
                    stats["read_errors"] += 1
                    stats["revoked_reads"] += not revoked.isdisjoint(actual)
                    stats["missing_live_reads"] += bool(expected - actual)
                    stats["independent_errors"] += key == "independent"
                    stats["new_write_errors"] += "N1" in expected and "N1" not in actual
                    old = stats["counterexample"]
                    if old is None or len(prefix) < len(old["events"]):
                        stats["counterexample"] = dict(events=list(prefix), key=key,
                                                       expected=sorted(expected), read=sorted(actual))
        for store, stats in stores:
            stats["failed_orders"] += store.policy in failed
            stats["recomputations"] += store.rebuilt
            stats["rejected_fills"] += store.rejected
    steps = orders * len(EVENTS)
    return dict(status="PARTIAL", evidence="synthetic_only", schedules=orders,
                constraint="capture before publish", steps=steps,
                reads_per_policy=steps * len(PARENTS), independent_reads=steps,
                new_write_reads=new_reads, stale_fills=stale_opportunities, reports=reports,
                limits="Finite atomic schedules, symbolic contributions, no service or weight erasure.")
