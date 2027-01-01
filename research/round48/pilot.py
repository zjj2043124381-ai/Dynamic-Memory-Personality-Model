"""Recreate R48 exploratory summaries from the C-only, pre-cutoff packet."""
import json
from math import fsum
from pathlib import Path

from dmpm.activation_cost import encode
from dmpm.guarded_exit import priors
from dmpm.safe_strength import ARMS, State, predict
from .source import checksum


def development(folder):
    root = Path(folder)
    info = json.loads((root/"manifest").read_bytes())
    if (not info["pilot"] or checksum(root/"test") !=
            "8506ca1c2f5629c3dffe7f24ca826c4d70b9add5f77ab73810b2324875766986"
            or checksum(root/"fit") != "5b517a1cc932e2a262d3e468b20f37be71c8e1221c09ee024651fab4c6aef4a7"):
        raise ValueError("pilot only")
    model = priors(json.loads((root/"fit").read_bytes()))
    summaries = {a: [] for a in ARMS}
    from dmpm.cross_memory import clip
    grid = {(a/100, b/100): [] for a in (0, 10, 18, 25, 35) for b in (65, 75, 85, 95)}
    with (root/"test").open("rb") as people:
        for row in people:
            h = json.loads(row)
            for arm in ARMS:
                summaries[arm].append(predict(h, arm, model))
            state = State()
            points = []
            for targets, context in h:
                if targets:
                    batch = []
                    for k, y in targets:
                        s, m = state.local.get(k, (0., 0))
                        batch.append((model[k], state.s/(state.n+6), s/(m+6), y))
                    points.append(batch)
                state.update(context, model)
            for (a, b), values in grid.items():
                values.append(fsum(fsum((clip(i)+b*(clip(i+((1-a)*g+a*l))-clip(i))-y)**2
                                        for i, g, l, y in batch)/len(batch)
                                    for batch in points)/len(points))
    def describe(v):
        return dict(mean=fsum(v)/len(v),
                    harmed=sum(x-i > 1e-14 for x, i in zip(v, summaries["item"], strict=True)))
    best = min(grid, key=lambda k: fsum(grid[k]))
    return dict(status="PARTIAL", release="BLOCKED", development=True, manifest=info,
                grid=[dict(local=a, strength=b, **describe(v)) for (a, b), v in grid.items()],
                selected=list(best), locked={a: describe(v) for a, v in summaries.items()})


if __name__ == "__main__":
    import sys
    out = development(sys.argv[1])
    with Path(sys.argv[2]).open("xb") as f:
        f.write(encode(out)+b"\n")
    print(out["selected"], out["locked"])
