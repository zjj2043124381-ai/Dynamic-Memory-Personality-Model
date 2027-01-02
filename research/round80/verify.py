"""R80 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from hashlib import sha256

from dmpm.activation_cost import encode
from . import model as m, audit, meter

REG = "490f34804ed463767d0dd078e34b3911304258d4"
PINS = {
    "research/round80/PROTOCOL.md": "7344f7731997454c051dae68ff932094bf7bc4ebb0355efda5a7c144e40132b6",
    "research/round80/__init__.py": "4fe57c26c4c4f74a495e97516b2b1e0ac0faa34a5ed06f1a95451deee1905ddd",
    "research/round80/audit.py": "463bb44f77bc9b017b26706781c300619a9a60b12c48cc5057f09d3bf4657eb8",
    "research/round80/meter.py": "b5d1ad62f03a47a1cea41a459f27f6388d461dade220b3a8e24ea66df0ca67ae",
    "research/round80/model.py": "16d96bda53b05730a397dbe2d18fa299b04eb5c5e828eb973599adb73b11af1f",
    "tests/test_r80_success.py": "ba4e2bfaf0c2b8f4eb7ae89f19a731372359a944be70b6b541dc38f4e6f6b031",
    "research/round80/results.json": "2107a010a6d658fb884d4715d50c4b40b8996cbec024b75cc6ef0d9b99404d96",
    "research/round80/budget.json": "01d1f0f6a1c9a0ef6b00e51d210ce00f840166cf80aab191478376b16e944ddf",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def publish(report):
    report = dict(report)
    report["fitted_model_digest"] = sha256(encode(report.pop("model"))).hexdigest()
    return report


def checks(report, bill):
    if (report["seeds"] != list(m.FORMAL) or report["profiles_per_seed"] != 6
            or set(report["scenes"]) != set(m.SCENES) or bill["seeds"] != report["seeds"]
            or bill["trials"] != 3 or bill["strict_cost"] is not False):
        raise ValueError("incomplete formal ledger")
    for x in report["scenes"].values():
        if x["profiles"] != 180 or x["replay_checks"] != 37440:
            raise ValueError("unexpected paired or independent sample size")
        for policy in ("clean", "perturbed"):
            if set(x[policy]) != set(m.ARMS):
                raise ValueError("missing comparator")
            for t in x[policy].values():
                if (t["slots"] != 8640 or t["payload_bytes"] != 64*8640
                        or t["corrections"] + t["regressions"] != t["overrides"]):
                    raise ValueError("incorrect exposure or decision count")
    if not meter.verify(bill) or not meter.check_traces(bill):
        raise ValueError("unmatched process receipts")


def run():
    archive.check()
    result = publish(audit.report(m.FORMAL))
    archive.match("results", result)
    checks(result, archive.load("budget"))
    print("R80 paired forecasts and 39 worker ledgers verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
