"""Post hoc R57 forecast alternatives, without a new fit or price search.

Each rule uses only the frozen fit prevalence and the currently available
prefix. The historical 3 and 4 pseudo-counts and equal mixture are fixed.
Report raw paired errors and separately the effect of the forward policy's
internal fees. Candidate forecasts are alternative baselines, not actions
admitted by the R57 gate. No worker meter, confidence test or safety pass.
"""

from statistics import fmean

from dmpm import forward_memory as m
from research.round54.evaluate import summaries

RULES = ("constant", "prior_window", "personal", "latest", "half")
REFERENCES = ("window", "forward", "logit")


def forecasts(events, mu):
    """After response 1, predict each next response before seeing its label."""
    if not 0 <= mu <= 1:
        raise ValueError("invalid development prevalence")
    recent, last = [], {}
    hits = pooled = 0
    for n, (_, k, y) in enumerate(events):
        if n:
            w = (3*mu + sum(recent)) / (3 + len(recent))
            person = (3*mu + hits) / (3 + n)
            group = (4*mu + pooled) / (4 + len(last))
            yield (mu, w, person, group, .5*(w + group))
        if y not in (0, 1):
            raise ValueError("invalid label")
        recent = recent[-4:] + [y]
        hits += y
        pooled += y - last.get(k, 0)
        last[k] = y


def _risks(predictions, window):
    """W-relative account under zero candidate fees and next-step feedback."""
    balance = worst = realized = 0.
    for p, event in zip(predictions, window, strict=True):
        bound = max((p-y)**2 - (event.w-y)**2 for y in (0, 1))
        worst = max(worst, balance + bound)
        balance += (p-event.y)**2 - (event.w-event.y)**2
        realized = max(realized, balance)
    return worst, realized


def _pair(candidate, reference):
    gaps = [a-b for a, b in zip(candidate, reference, strict=True)]
    return dict(gain=-fmean(gaps), harmed=sum(g > m.EPS for g in gaps),
                improved=sum(g < -m.EPS for g in gaps),
                worst_excess=max(gaps), tail_excess=summaries(gaps)["cvar05"])


def report(rows, model):
    """Return only aggregate Brier losses. Positive gain favors candidate."""
    panels = {"first_two": 2, "first_eight": 8, "all": None}
    scores = {panel: {k: [] for k in RULES + REFERENCES + ("forward_charged",)}
              for panel in panels}
    risk = {k: [] for k in RULES}
    for _, events in rows:
        if len(events) < 2:
            raise ValueError("missing forecast")
        refs = {a: list(m.run(events, m.subset(model, a), a, trace=True)) for a in REFERENCES}
        window = refs["window"]
        values = {k: [e.raw for e in seq] for k, seq in refs.items()}
        values["forward_charged"] = [e.raw + e.fee for e in refs["forward"]]
        for k, ps in zip(RULES, zip(*forecasts(events, model["mu"]), strict=True), strict=True):
            values[k] = [(p-e.y)**2 for p, e in zip(ps, window, strict=True)]
            risk[k].append(_risks(ps, window))
        for key, end in panels.items():
            for name, series in values.items():
                scores[key][name].append(fmean(series[:end]))

    size = len(risk["constant"])
    if not size:
        raise ValueError("empty panel")
    result = {}
    for panel, group in scores.items():
        result[panel] = {
            name: dict(raw=summaries(group[name]), vs={k: _pair(group[name], group[k])
                       for k in REFERENCES + ("forward_charged",)})
            for name in RULES}
    bounds = {}
    for name, series in risk.items():
        possible, actual = zip(*series, strict=True)
        bounds[name] = dict(
            unsafe_people=sum(x > m.LIMIT + m.EPS for x in possible),
            breached_people=sum(x > m.LIMIT + m.EPS for x in actual),
            max_pre_label=max(possible), max_realized=max(actual))
    return dict(scope="Post hoc on scored R57 pupils, no retuning or new meter",
                unit="Brier per forecast, mean within person then across people",
                gain="reference minus alternative, positive favors alternative",
                cost="Raw except forward_charged. Alternative tariff set to zero. No strict cost pass.",
                risk="All prefixes vs W, free alternatives, immediate feedback, no safety enforcement",
                people=size, panels=result, prefix=bounds)
