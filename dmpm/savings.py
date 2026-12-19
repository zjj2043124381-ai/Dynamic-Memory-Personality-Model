"""Forward extrapolation of relearning savings and a separate recognition check.

This is a descriptive check of curve shapes for relearning savings. It does
not measure personality, choices, context effects or individual event histories.
"""

from math import ceil, fsum, log1p, log2, sqrt
from statistics import fmean

# Murre & Dros (2015), Table 3, CC BY 4.0. Attribution and changes in study().
_TABLE = {
    "Ebbinghaus": ((19, 63, 525), (.582, .442, .358, .337, .278, .254, .211)),
    "Mack": ((20, 60, 540), (.544, .432, .285, .316, .365, .309, .258)),
    "Seitz": ((20, 60, 540), (.442, .325, .270, .270, .286, .205, .201)),
    "Dros": ((20, 60, 540), (.472, .373, .276, .317, .230, .168, .041)),
}
_LATER = (1, 2, 6, 31)
_C = 3.3501864283593434  # 2**(-C) + 2**(-C/22.5) = 1
_KERNELS = {
    "single": lambda x: 2 ** (-x),
    "dual": lambda x: (2 ** (-_C * x) + 2 ** (-_C * x / 22.5)) / 2,
    "hyperbolic": lambda x: 1 / (1 + x),
    "power": lambda x: 1 / sqrt(1 + 3 * x),
}
_MODELS = (*_KERNELS, "logtime", "last", "mean")


def _predict(days, y, target):
    """Fit on the given prefix only. The target delay is used for prediction."""
    if (len(days) != len(y) or len(y) < 4 or days[0] < 0 or target <= days[-1]
            or any(a >= b for a, b in zip(days, days[1:]))):
        raise ValueError("need four or more increasing training delays before the target")
    u = min(t for t in days if t > 0)
    upper = ceil(4 * log2(days[-1] / u)) + 24
    m = fmean(y)
    # (training SSE, raw prediction, H, slope, intercept, boundary)
    constant = (fsum((v - m) ** 2 for v in y), m, None, 0.0, m, None)

    def solve(fn, h=None, edge=None):
        z = [fn(t) for t in days]
        mid = fmean(z)
        den = fsum((x - mid) ** 2 for x in z)
        cov = fsum((x - mid) * (v - m) for x, v in zip(z, y))
        if den == 0 or cov <= 0:
            return constant
        a = cov / den
        sse = fsum((v - m - a * (x - mid)) ** 2 for x, v in zip(z, y))
        return sse, m + a * (fn(target) - mid), h, a, m - a * mid, edge

    def pick(rows):
        limit = min(row[0] for row in rows) + 1e-12
        return next(row for row in rows if row[0] <= limit)

    fitted = {}
    for name, kernel in _KERNELS.items():
        options = [constant]
        for j in range(-24, upper + 1):
            h = u * 2 ** (j / 4)
            edge = "low" if j == -24 else "high" if j == upper else None
            options.append(solve(lambda t: kernel(t / h), h, edge))
        fitted[name] = pick(options)
    fitted["logtime"] = pick([constant, solve(lambda t: -log1p(t / u))])
    fitted["last"] = (None, y[-1], None, None, None, None)
    fitted["mean"] = constant
    return {
        name: dict(prediction=min(1.0, raw), raw_prediction=raw, h_days=h,
                   a=a, b=b, train_sse=sse, grid_edge=edge)
        for name, (sse, raw, h, a, b, edge) in fitted.items()
    }


def _curve(minutes, y):
    days = [t / 1440 for t in minutes] + list(_LATER)
    folds = []
    for n in range(4, len(days)):
        models = _predict(days[:n], y[:n], days[n])
        for result in models.values():
            result["ae_pp"] = 100 * abs(result["prediction"] - y[n])
        folds.append(dict(n_train=n, train_end_days=days[n - 1], test_days=days[n],
                          observed=y[n], models=models))
    return dict(first_minutes=list(minutes), later_days=list(_LATER),
                days=days, savings=list(y), folds=folds)


def _summary(curves, rolling):
    def scores(mae):
        return dict(mae_pp=mae, minus_dual_pp={k: v - mae["dual"] for k, v in mae.items()})

    by_curve = {}
    count = 0
    for name, curve in curves.items():
        folds = curve["folds"] if rolling else curve["folds"][-1:]
        count += len(folds)
        by_curve[name] = scores({
            k: fmean(f["models"][k]["ae_pp"] for f in folds) for k in _MODELS
        })

    def average(skip=None):
        return scores({
            k: fmean(v["mae_pp"][k] for n, v in by_curve.items() if n != skip)
            for k in _MODELS
        })

    return dict(**average(), n_predictions=count, by_curve=by_curve,
                leave_one_out={name: average(name) for name in curves})


def _frozen_five(curves):
    """Both horizons use exactly the same training prefix, ending on day 2."""
    out = {}
    for name, c in curves.items():
        t, y = c["days"], c["savings"][:5]
        first, last = (_predict(t[:5], y, target) for target in t[5:7])
        out[name] = {}
        for model in _MODELS:
            a, b = first[model]["prediction"], last[model]["prediction"]
            out[name][model] = dict(predictions=[a, b], drop_pp=100 * (a - b))
    return out


def _selection_six(curves):
    """Choose a family by early errors. Fit its parameters on the target's own prefix."""
    errors, final = {}, {}
    for name, c in curves.items():
        t, y = c["days"], c["savings"][:6]
        early = [_predict(t[:i], y[:i], t[i]) for i in (4, 5)]
        errors[name] = {
            k: fmean(100 * abs(row[k]["prediction"] - y[i]) for i, row in enumerate(early, 4))
            for k in _MODELS
        }
        final[name] = _predict(t[:6], y, t[6])
    out = {"self": {}, "others": {}}
    for name in curves:
        others = [e for p, e in errors.items() if p != name]
        for rule, donors in (("self", [errors[name]]), ("others", others)):
            score = {k: fmean(e[k] for e in donors) for k in _MODELS}
            limit = min(score.values()) + 1e-12
            k = next(k for k in _MODELS if score[k] <= limit)
            out[rule][name] = dict(model=k, prediction=final[name][k]["prediction"])
    return out


def _checks(curves):
    frozen, selected = _frozen_five(curves), _selection_six(curves)
    observed = {name: c["savings"][5:7] for name, c in curves.items()}
    five = dict(test_days=[6, 31], by_curve=frozen, mae_pp={}, mean_drop_pp={},
                observed_mean_drop_pp=fmean(100 * (a - b) for a, b in observed.values()))
    for k in _MODELS:
        five["mae_pp"][k] = [
            fmean(100 * abs(row[k]["predictions"][i] - observed[p][i])
                  for p, row in frozen.items())
            for i in (0, 1)
        ]
        five["mean_drop_pp"][k] = fmean(row[k]["drop_pp"] for row in frozen.values())
    six = dict(rule="Exploratory day 31 prediction. Select by mean absolute error at points "
                    "5 and 6 on self or the other three. Ties within 1e-12 pp use model order.",
               model_order=list(_MODELS))
    for rule, rows in selected.items():
        mae = fmean(100 * abs(row["prediction"] - observed[p][1]) for p, row in rows.items())
        six[rule] = dict(by_curve=rows, mae_pp=mae)
    return five, six


def _units(curves):
    """Three measurements on the SAME material, not three additional curves."""
    # Table 1 row means (training, relearning), rounded by the authors.
    repetitions = [(30.77, 16.26), (30.64, 19.22), (31.07, 22.48), (31.22, 21.33),
                   (31.42, 24.19), (31.21, 25.97), (29.44, 28.23)]
    # Table 2, sums of the individual rows by delay, not the printed summary.
    seconds = [(18400, 10655), (18420, 12245), (16070, 11710), (18605, 12750),
               (18600, 14150), (18830, 15355), (16835, 15320)]

    def recompute(pairs):
        savings = [1 - r / t for t, r in pairs]
        alternate = _curve(_TABLE["Dros"][0], savings)
        all_four = dict(curves, Dros=alternate)
        return dict(inputs=[list(z) for z in pairs], savings=savings,
                    longest=_summary(all_four, False)["mae_pp"],
                    rolling=_summary(all_four, True)["mae_pp"])

    return dict(
        source="Murre & Dros (2015), Tables 1 and 2, same attribution as Table 3",
        change="Replace only Dros, refitting the whole prefix. No mixing of units. "
               "Four curves weighted equally, MAE in percentage points.",
        repetitions=recompute(repetitions), seconds=recompute(seconds),
        warning="Only the ratios from the printed repetition means round to Table 3. "
                "The raw workbook formula is unknown. Table 2 day-six summary is zero "
                "despite nonzero savings in the rows. No drift correction applied.",
    )


def _recognition():
    """Two points determine each extrapolation. Keep the seventh day for scoring."""
    # Chen & Yang (2020), Tables 1 and 2. Hit-FA times 100, in percentage points.
    printed = [[49, 35, 24], [33, 28, 20], [24, 15, 9],
               [79, 55, 40], [51, 38, 29], [39, 23, 11]]
    hit = [[77, 64, 49], [75, 70, 49], [51, 43, 31],
           [93, 79, 61], [83, 76, 55], [66, 46, 27]]
    fa = [[28, 30, 25], [42, 41, 29], [27, 28, 22],
          [14, 24, 21], [33, 38, 26], [27, 23, 18]]
    components = [[h - f for h, f in zip(hit_row, fa_row)]
                  for hit_row, fa_row in zip(hit, fa)]
    ratio = log2(7) / log2(144)  # 10 minutes -> one day -> seven days

    def compare(rows):
        first, day, week = zip(*rows)
        predictions = dict(
            power=[b * (b / a) ** ratio for a, b in zip(first, day)],
            logtime=[b + ratio * (b - a) for a, b in zip(first, day)],
            last=list(day),
        )

        def interaction(v):
            # Effect of repetition for similar pairs minus that for different pairs.
            return (v[4] - v[1]) - (v[5] - v[2])

        def score(pred, adjustment=0., end=6):
            error = [p - y - adjustment for p, y in zip(pred[:end], week[:end])]
            return dict(mae_pp=fmean(map(abs, error)), mse_pp2=fmean(e*e for e in error),
                        over=sum(e > 0 for e in error))

        return dict(inputs_pp=rows, predictions_pp=predictions,
                    scores={k: score(v) for k, v in predictions.items()},
                    omit_last_row={k: score(v, end=5) for k, v in predictions.items()},
                    minus_six_pp={k: score(v, 6.) for k, v in predictions.items()},
                    interaction_pp=list(map(interaction, (first, day, week))),
                    predicted_interaction_pp={k: interaction(v) for k, v in predictions.items()})

    return dict(
        title="Multiple Exposures Enhance Both Item Memory and Contextual Memory Over Time",
        authors="Chen & Yang (2020)", doi="https://doi.org/10.3389/fpsyg.2020.565169",
        license="https://creativecommons.org/licenses/by/4.0/",
        source="Tables 1 and 2, printed Hit-FA, Hit and FA, multiplied by 100.",
        design="Rows: same, similar, different, once then three times. Columns: 10 min, "
               "one day, seven days. Different materials at each delay. Refit each row. "
               "These six means are not six independent samples or individual trajectories.",
        changes="Forecast using first two points. Last is a carry-forward baseline. "
                "Interaction = repeat advantage for similar minus different. "
                "Subtracting six percentage points is post-hoc sensitivity only.",
        conflict="Table 2 different, seven days: 27 - 18 = 9 versus printed 11.",
        hit_pp=hit, false_alarm_pp=fa, printed=compare(printed), recomputed=compare(components),
    )


def study() -> dict:
    """Main scores use Table 3. Keep the units and recognition checks separate."""
    curves = {name: _curve(minutes, y) for name, (minutes, y) in _TABLE.items()}
    source = dict(
        authors=["Jaap M. J. Murre", "Joeri Dros"], year=2015, journal="PLOS ONE",
        title="Replication and Analysis of Ebbinghaus’ Forgetting Curve", table=3,
        doi="https://doi.org/10.1371/journal.pone.0120644",
        license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
        changes="Table 3 savings as proportions. First three delays divided by 1440 "
                "to convert minutes to days. Predictions and scores added.",
    )
    design = dict(
        protocol="P1", sources=1, curves=len(curves), minimum_train=4,
        scope="Relearning savings only. No personality or choice outcomes.",
        forecast="Longest delay held out. Rolling expands one step at a time and includes it.",
        model="b + a K(t/H), a >= 0. H is the kernel half-life in days.",
        kernels=dict(single="2^(-x)", dual="(2^(-c x) + 2^(-c x/22.5))/2",
                     hyperbolic="1/(1+x)", power="1/sqrt(1+3x)", x="t/H", c=_C),
        baselines="b - a log(1+t/u), a >= 0, last training value, training mean",
        grid="u=min positive training day, v=max training day. H=u*2^(j/4), "
             "j=-24 through ceil(4 log2(v/u))+24 inclusive.",
        fit="Equal training point weights. Among fits within 1e-12 of minimum raw SSE, "
            "prefer constant, then smallest H.",
        score="Keep negative savings. Cap predictions at 1 for scoring only. "
              "100 * absolute error, averaged within curve then equally across curves.",
        primary="Longest-delay single minus dual MAE in percentage points. Positive favors dual.",
        sensitivity="Leave one entire curve out of the average. No population inference.",
    )
    five, six = _checks(curves)
    return dict(synthetic=False, source=source, design=design, curves=curves,
                longest=_summary(curves, False), rolling=_summary(curves, True),
                frozen_five=five, selection_six=six,
                measurement=_units(curves), recognition=_recognition())
