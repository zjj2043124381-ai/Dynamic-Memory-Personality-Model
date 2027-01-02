"""Verify R86 archived aggregates and implementation. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import fixtures, audit, meter

REG = "b30e63e6b5655e81ffd4c9b1ddc05f600b7c21be"
PINS = {
    "research/round86/PROTOCOL.md": "ce467b6b0a1b0b230714faa91ee0fbefe252edc8c36f8fa2a0405a0389c5e192",
    "research/round86/audit.py": "2c10803358199bae10ed1dbdcb789dfd5123994a30f6436b392f89262e8986ca",
    "research/round86/fixtures.py": "4997a2b2a085e620058c4f1d06c5e017dd14a873fda8cd500f69b8cd59c73e8d",
    "research/round86/meter.py": "70378e6abd6b81fa43fc29fc5fbc4e3f0298209879114f37f7e6de1566ea9cd2",
    "research/round86/network.py": "f430ab7712fcb293b53f590bd0cc5a5679e03da2520f46bc7257c303da66ce7b",
    "tests/test_r86_meter.py": "7f1175c2ce7236c036b984a05b638aa81c2d902108409ad1bdec413fcfa21d59",
    "tests/test_r86_retrieval.py": "c34e0ddfb8623d1ec0af9e3575dd82b8b3741db47bdee743c588930ac073f640",
    "research/round86/results.json": "7438ab2ac241d6467ab539ea73ef7f69c4647ed1425af14a38be2a4f06905891",
    "research/round86/budget.json": "4289ee05352f7f037901d30112be547c7123264355f254b16c78ccd08236d9de",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def check(report, bill):
    if (report["seeds"] != list(fixtures.FRESH) or set(report["panels"]) != {"0","128","1024"}
            or len(bill["runs"]) != 99 or report["strict_cost"] or bill["strict_cost"]):
        raise ValueError("incorrect trial counts")
    for panel in report["panels"].values():
        arms = panel["arms"]
        counts = arms["three"]
        if (counts["n"] != 4440 or counts["applicable"] != 3000 or
                counts != arms["index"] or counts != arms["scan"]
                or counts["opened"] != arms["uniform"]["opened"] or
                counts["correct_use"]+counts["wrong"]+counts["unsafe"] != counts["answers"]):
            raise ValueError("different retrieval or unmatched queries")


def run():
    archive.check()
    report = audit.assess(fixtures.FRESH)
    archive.match("results", report)
    bill = archive.load("budget")
    check(report, bill)
    if not meter.verify(bill, REG, fresh=True):
        raise ValueError("receipt mismatch")
    print("R86 retrieval trajectories and 99 metered runs verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
