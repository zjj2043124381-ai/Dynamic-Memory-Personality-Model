"""R48: label-free Brier reserve for one account, equal weight per scored day.

The caller fixes w for the account, starts at zero and carries credit only
forward on the same panel. Independent panels need their own reserves.
For M=(1-w)I+wA, either label leaves w(1-w)(I-A)^2 of unused loss
allowance. A fixed interpolation never spends that allowance.
"""
from math import fsum, hypot, isfinite, sqrt, ulp


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("expected a real number")
    try:
        x = float(value)
    except OverflowError as exc:
        raise ValueError("non-finite input") from exc
    if not isfinite(x):
        raise ValueError("non-finite input")
    return x


def _prob(value):
    x = _number(value)
    if not 0 <= x <= 1:
        raise ValueError("expected a probability")
    return x


def _balance(value):
    x = _number(value)
    if x < 0:
        raise ValueError("negative credit")
    return x


def _margin(i, a, w, p):
    # Factored differences avoid subtracting nearly equal squared losses.
    return min((1-w)*(i-p)*(i+p) + w*(a-p)*(a+p),
               (1-w)*(p-i)*((1-i)+(1-p)) + w*(p-a)*((1-a)+(1-p)))


def margin(i, a, w, p):
    """Minimum over y=0,1 of (1-w)(i-y)^2 + w(a-y)^2 - (p-y)^2."""
    return _margin(_prob(i), _prob(a), _prob(w), _prob(p))


def _project(i, a, w, proposal, credit):
    lo, hi = (i, a) if i <= a else (a, i)
    if i == a:
        return i
    if credit >= 1:
        return min(hi, max(lo, proposal))
    if credit == 0 and w in (0, 1):
        return a if w else i
    # Intersect with [1-sqrt(q1+credit), sqrt(q0+credit)].
    # Rationalize the lower bound near zero. hypot preserves tiny inputs.
    u, v, r = sqrt(1-w), sqrt(w), sqrt(credit)
    upper = hypot(u*i, v*a, r)
    root = hypot(u*(1-i), v*(1-a), r)
    lower = (1-root if root < .5 else
             fsum(((1-w)*i*(2-i), w*a*(2-a), -credit))/(1+root))
    return min(hi, max(lo, min(upper, max(lower, proposal))))


def project(i, a, w, proposal, credit=0.):
    """Project a proposed probability using only previously earned credit."""
    return _project(_prob(i), _prob(a), _prob(w), _prob(proposal), _balance(credit))


def day(priors, anchors, w, proposals, credit):
    """Return predictions and next credit. No intra-day credit transfer.

    Each target gets the same opening allowance. Since the day is scored
    by its mean, even the worst possible daily debit is at most credit.
    """
    w, credit = _prob(w), _balance(credit)
    predictions, margins = [], []
    for i, a, q in zip(priors, anchors, proposals, strict=True):
        i, a, q = _prob(i), _prob(a), _prob(q)
        p = _project(i, a, w, q, credit)
        predictions.append(p)
        margins.append(_margin(i, a, w, p))
    if not predictions:
        raise ValueError("empty day")
    balance = credit + fsum(margins)/len(margins)
    if balance < -16*ulp(1.):
        raise ArithmeticError("loss reserve overdrawn")
    return predictions, max(0., balance)
