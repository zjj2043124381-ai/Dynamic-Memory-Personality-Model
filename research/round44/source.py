"""Double holdout on verified EdNet prefixes. Never persist student identifiers."""
from collections import Counter
import csv
from hashlib import sha256
from heapq import nsmallest
from io import TextIOWrapper
from pathlib import Path
import re
from zipfile import ZipFile

from dmpm.activation_cost import encode
from research.round43.source import CONTENT, KT, account, catalog, rank, verify

SKIP = 36859
HALF = 2400
QUOTA = {"fit": 3200, "test": 2*HALF}


FOLLOW_SKIP = 70700


def pool(bundle, follow=False):
    x = sha256(f"r44|{bundle}".encode("ascii")).digest()[0]
    if follow:
        x = (x-80) % 256
    return "A" if x < 40 else "B" if x < 80 else "C"


def pack(history, side, pools):
    """1 = update, 0 = sealed, 2 = eligible target. Keep every group clock."""
    seen = set()
    out = []
    for b, part, items in history:
        role = 1 if pools[b] == "C" else 2 if pools[b] == side and b not in seen else 0
        out.append([role, b, part, [y for _, y in items] if role else []])
        seen.add(b)
    return out


def prepare(kt, content, folder, *, novel=None, follow=False):
    verify(kt, KT)
    verify(content, CONTENT)
    meta = catalog(content)
    skip = FOLLOW_SKIP if follow else SKIP
    pools = {b: pool(b, follow) for _, b, _, _ in meta.values()}
    if len({v[0] for v in meta.values()}) != len(meta):
        raise ValueError("nonunique numeric question")
    fit, tests = [], {"A": [], "B": []}
    counts = Counter()
    old_items, old_bundles = set(), set()
    target_q, target_b = ({"A": set(), "B": set()} for _ in range(2))
    context_q, context_b = set(), set()
    if novel is not None and novel:
        raise ValueError("expected empty sensitivity map")
    previous = turn = 0
    with ZipFile(kt) as z:
        names = [k for k in z.namelist() if re.fullmatch(r"KT1/u[0-9]+\.csv", k)]
        if len(names) != len(set(names)) or len(names) != 784309:
            raise ValueError("unexpected KT1 membership")
        keys = nsmallest(skip+80000, names, key=rank)
        for i, name in enumerate(keys):
            if i < 700 or 21515 <= i < skip:
                continue
            with z.open(name) as raw:
                era, h = account(csv.reader(TextIOWrapper(raw, encoding="utf-8-sig")), meta)
            if i < skip:
                if era == "old" and previous < 4800:
                    previous += 1
                    old_bundles.update(b for b, _, _ in h)
                    old_items.update(q for _, _, items in h for q, _ in items)
                continue
            if era == "old":
                if len(fit) == QUOTA["fit"]:
                    counts["full_fit"] += 1
                    continue
                fit.append(pack(h, None, pools))
                counts["fit"] += 1
            elif era == "test":
                side = "AB"[turn % 2]
                turn += 1
                row = pack(h, side, pools)
                if len(tests[side]) == HALF:
                    counts["full_"+side] += 1
                    continue
                if not any(g[0] == 2 for g in row):
                    counts["no_target_"+side] += 1
                    continue
                if novel is not None:
                    idx = len(tests[side])+(HALF if side == "B" else 0)
                    novel[idx] = {j: [y for q, y in h[j][2] if q not in old_items]
                                  for j, g in enumerate(row) if g[0] == 2}
                tests[side].append(row)
                counts[side] += 1
                for (role, b, _, _), (_, _, items) in zip(row, h):
                    if role == 2:
                        target_q[side].update(q for q, _ in items)
                        target_b[side].add(b)
            else:
                counts[era] += 1
                continue
            for b, _, items in h:
                if pools[b] == "C":
                    context_b.add(b)
                    context_q.update(q for q, _ in items)
            if len(fit) == QUOTA["fit"] and all(len(x) == HALF for x in tests.values()):
                break
    if previous != 4800 or counts["fit"] != QUOTA["fit"] or min(counts["A"], counts["B"]) != HALF:
        raise ValueError("unfilled quotas")
    overlaps = {}
    for k, context, target, prior in (("bundles", context_b, target_b, old_bundles),
                                      ("questions", context_q, target_q, old_items)):
        if context & (target["A"] | target["B"]) or target["A"] & target["B"]:
            raise ValueError("support crossed")
        overlaps[k] = dict(context=len(context), A=len(target["A"]), B=len(target["B"]),
                           cross_panel=0, cross_context=0, r43_fit_router_A=len(target["A"] & prior),
                           r43_fit_router_B=len(target["B"] & prior))
    root = Path(folder)
    root.mkdir(exist_ok=True)
    panels = {}
    for k, data in (("fit", fit), ("test", tests["A"]+tests["B"])):
        body = encode(data)
        with (root/k).open("xb") as f:
            f.write(body)
        panels[k] = dict(accounts=len(data), sha256=sha256(body).hexdigest(),
                         batches=sum(map(len, data)),
                         updates=sum(r == 1 for h in data for r, *_ in h),
                         targets=sum(r == 2 for h in data for r, *_ in h),
                         answers=sum(len(y) for h in data for r, _, _, y in h if r == 2))
    manifest = dict(panels=panels, kt=KT, content=CONTENT, flow=counts,
                    skipped=skip, scanned=sum(counts.values()), support=overlaps)
    with (root/"manifest").open("xb") as f:
        f.write(encode(manifest))
    return manifest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for key in ("kt", "content", "folder"):
        parser.add_argument(key)
    parser.add_argument("--follow", action="store_true")
    print(prepare(**vars(parser.parse_args())))
