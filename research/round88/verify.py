"""Verify R88 archived aggregates and implementation. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import study

REG = "5d6970620816e9a61d5ccc9668a254de0ddc150c"
PINS = {
    "research/round88/PROTOCOL.md": "c7946842227f0ada77fe6bc34e074e88680096565b558efbeb4c2cc5254ad955",
    "research/round88/policy.py": "5a28f65b2b151881fd2ec1fc19e9dffece1d92a16ea2b93b97fdc46be20fd86d",
    "research/round88/replay.py": "beaccd66e0eefa69917fabaa3814e82d98775c632a72929b67279dd5ed3fc2d9",
    "research/round88/scene.py": "7e5d61a2349f2d17cd28ba4430babcae0b907cf459aa8951fb5f010dcb75b442",
    "research/round88/study.py": "d7ea8e36d8994a65775c64394e1e11e981fb399248e1da09815b007d55f8abd3",
    "tests/test_r88_evidence.py": "ee19ef9009a62a5d5112c874e1e724565cd007429b007be3b872212aaefe59d4",
    "research/round88/results.json": "8c5e75a2fe740e860517e7bce59d90d13f26f94281604460ff8354f0d8b03b6b",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f",
    "research/round86/fixtures.py": "4997a2b2a085e620058c4f1d06c5e017dd14a873fda8cd500f69b8cd59c73e8d",
    "research/round86/network.py": "f430ab7712fcb293b53f590bd0cc5a5679e03da2520f46bc7257c303da66ce7b",
    "research/round86/audit.py": "2c10803358199bae10ed1dbdcb789dfd5123994a30f6436b392f89262e8986ca"
}
archive = Archive(__file__, PINS)


def check(x):
    scenes = {"independent","hidden_copy","marked_copy","mislabel","drift"}
    if (x["profiles"] != 720 or x["seeds"] != list(range(88071,88101))
            or set(x["panels"]) != scenes or x["strict_cost"]):
        raise ValueError("missing fresh test")
    for p in x["panels"].values():
        for a in ("value", "blind", "spread", "uncertainty", "paid_ignore", "naive"):
            v = p["arms"][a]
            if v["n"] != 8640 or v["contacts"] != 2160 or v["fees"] != 8640:
                raise ValueError("different exposure")


def run():
    archive.check()
    x = study.report(fresh=True)
    check(x)
    archive.match("results", x)
    print("R88 three-slot counterfactuals verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
