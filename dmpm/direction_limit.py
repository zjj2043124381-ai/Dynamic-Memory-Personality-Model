"""R50 binary Brier shifts with a common cap for both directions."""
from math import isfinite, nextafter, sqrt

from .dual_envelope import excess


def _number(x):
    if (isinstance(x, bool) or not isinstance(x, (int, float))
            or isinstance(x, float) and not isfinite(x)):
        raise ValueError("finite real number required")
    return x


def _check(b, shift):
    if (not .01 <= _number(b) <= .99 or not -1 <= _number(shift) <= 1
            or not .01 <= b + shift <= .99):
        raise ValueError("base and shifted forecast must be in [.01, .99]")


def radius(b, amplitude, tau=.01):
    """Largest symmetric shift within price-free excess tau for both labels.

    The larger adverse increment is d*(2*max(b, 1-b)+d). Use the
    rationalized root, rounding inward for actual floating-point forecasts.
    """
    _check(b, 0.)
    if _number(amplitude) < 0 or _number(tau) < 0:
        raise ValueError("nonnegative amplitude and tolerance required")
    z = max(b, 1-b)
    t = min(tau, 1.)
    d = min(b-.01, .99-b, amplitude, t/(sqrt(z*z+t)+z))
    while d*(2*z+d) > t or b-d < .01 or b+d > .99:
        d = nextafter(d, 0.)
    while True:
        for p in (b-d, b+d):
            if excess(p, b) > t:
                # One ulp of p can exceed many ulps of d, or vice versa.
                d = min(nextafter(d, 0.), abs(nextafter(p, b)-b))
                break
        else:
            return d


def identity(b, shift, y):
    """Signed increase in squared error against b. Positive means worse."""
    _check(b, shift)
    if _number(y) not in (0, 1):
        raise ValueError("binary label required")
    return shift*(2*(b-y)+shift)


def risk(b, shift, eta, threshold=.008):
    """Expected gain, harm and adverse-event severity under Bernoulli(eta).

    Severity is zero for zero harm probability. Large harm is unconditional.
    A zero shift never counts as a harm, including at threshold zero.
    """
    _check(b, shift)
    if not 0 <= _number(eta) <= 1 or _number(threshold) < 0:
        raise ValueError("invalid success probability or harm threshold")
    if shift > 0:
        prob, severity = 1-eta, shift*(2*b+shift)
        gain = eta*shift*(2*(1-b)-shift)
    else:
        prob, severity = (eta if shift < 0 else 0.), -shift*(2*(1-b)-shift)
        gain = -(1-eta)*shift*(2*b+shift)
    harm = prob*severity
    large = severity+1e-14 >= threshold
    return dict(gain=gain, harm=harm, prob=prob, severity=severity if prob else 0.,
                large_prob=prob if large else 0., large_harm=harm if large else 0.)
