"""Publication-only transformation. Never used to decide a gate."""
from copy import deepcopy


def hide(rows, groups, field):
    # Remove all related component scores when a complementary difference
    # could reconstruct a small stratum. Preserve denominators and failures.
    groups = [k for k in groups if k in rows]
    counts = [rows[k][field] for k in groups]
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("invalid count")
    if any(0 < n < 10 for n in counts):
        for k in groups:
            if rows[k][field]:
                rows[k] = {x: rows[k][x] for x in (field, "queries") if x in rows[k]}
                rows[k]["suppressed"] = True


def publish(raw):
    if raw.get("status") != "PARTIAL" or raw.get("release") != "BLOCKED":
        raise ValueError("unexpected status")
    out = deepcopy(raw)
    for p in out["panels"].values():
        if out.get("diagnostic_only"):
            rows = p["support"]["panels"]
            hide(rows, ("same_only", "opposite_only", "both", "cold"), "people")
            hide(rows, ("seen", "unseen"), "people")
        else:
            hide(p["subgroups"], ("short", "longer", "cold"), "n")
            hide(p, ("conflicts",), "n")
    return out
