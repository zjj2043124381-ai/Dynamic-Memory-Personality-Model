"""R77 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import retrieval, audit, meter

REG = "77a9685c6a8c499aca668cd47d595ede73cf9768"
PINS = {
    "research/round77/PROTOCOL.md": "2d3fa99427a7e76998de5e09c9bc3bff802a8d5a4c9d87d30c7243aaf484894e",
    "research/round77/__init__.py": "fb99a074bba780bb78f9d84307c763973a4b0a8bdee7412a0e678ac5bff3bdcd",
    "research/round77/audit.py": "c7de2af4e1baad758904847102521d2dd447c02c40e2cae89ee3173ad137f919",
    "research/round77/meter.py": "2690df54b901d8cba9db64ba704d0d60d293fe7c5d20bcb82654a668f497f393",
    "research/round77/retrieval.py": "b9b70d1dc56a2cb0a2ac40a5968439678de8aefd6cbfb9b087bb517c3973cd7f",
    "tests/test_r77_retrieval.py": "c8d381359d6a2ac89b028f0ac0d7420a5a8536fe1e6ead95753dbfd39ee16ebf",
    "research/round77/results.json": "06bd1625ecc3eefc2163830827df4e1fe22262219bf44bd80b065d5bc2664690",
    "research/round77/budget.json": "9964c4730b241e2801051dcb2d7cba366372934310172d03fc9c3cfc417a47d5",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def validate(report, bill):
    if (report["seeds"] != list(retrieval.FORMAL)
            or bill["seeds"] != report["seeds"] or bill["profiles"] != 2
            or bill["loads"] != list(meter.LOADS) or bill["trials"] != 3
            or report["profiles_per_seed"] != 8 or report["panel"]["clutter"] != 128
            or report["forecasts_per_pair"] != 24 or report["stage"] != "formal"):
        raise ValueError("incomplete formal run")
    meter.verify(bill)
    if not meter.check_traces(bill):
        raise ValueError("unmatched billing trace")
    return dict(status="PARTIAL", release="BLOCKED", strict_process_cost=False,
                medians_and_max_graph=meter.summary(bill))


def run():
    archive.check()
    result = audit.report(retrieval.FORMAL)
    archive.match("results", result)
    validate(result, archive.load("budget"))
    print("R77 all archived forecasts and 81 process records matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
