"""R76 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import evaluate, policy

REG = "df074dea9d7a00b1214f3766eaaa78c153891758"
PINS = {
    "research/round76/PROTOCOL.md": "1f4bc3d80445de6a5e84b7d12fc8fa21aadaf3ad242465481b49ac5040a5df0e",
    "research/round76/__init__.py": "bc60ece5793864979edaf96da3e085dc42605320d90b0144e40815a83667576b",
    "research/round76/develop.py": "255f447b7d70642bec380512e43d3d4eab1bc381240a24968eeb4c84e85a8b9f",
    "research/round76/evaluate.py": "d5074270813f33b170c0d864e0403ccb02544423ae4024ebe71a3dd57c302955",
    "research/round76/policy.py": "e4fa7e9dbfdaf9c66484dbdb23473b70257594ef979ad8fc8082701f56ded651",
    "research/round76/replay.py": "16c42bb4319a8356f761bac32d07714b21c1171ec0dbefc472b938b078413f4a",
    "tests/test_r76_withdrawal.py": "98bb89e772a80b1100514f10bb0e0c6ab96f1fcd8d47f8dbb05dd3df29623106",
    "research/round76/results.json": "7e15cb7e691f12c828e5b6849047d38cf1f83dc8c9d58893ee4a799461a76f6a",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def renewal(result):
    rows = result["long"]["counts"]
    if result["seeds"] != list(policy.FRESH) or result["long"]["blocks"] != 160:
        raise ValueError("missing paired paths")
    for arm, stats in rows.items():
        if stats["people"] != 320 or stats["future_reads"] != 20480:
            raise ValueError("wrong number of paths")
        if arm != "refund" and (stats["max_true_paid"] > policy.B or stats["refundable_violation"]):
            raise ValueError("unpaid risk")
    a, b = rows["renew"], rows["personal"]
    rules = dict(coverage=a["any_reauthorized_material"] > b["any_reauthorized_material"],
                 harm=a["hurt_vs_base"] <= b["hurt_vs_base"],
                 worst=a["worst_mean_excess_or_zero"] <= b["worst_mean_excess_or_zero"],
                 mean=a["net_vs_base"] >= b["net_vs_base"])
    return dict(status="PARTIAL", release="BLOCKED", registration=REG, tests=rules,
                joint=all(rules.values()))


def run():
    archive.check()
    result = evaluate.report(fresh=True)
    archive.match("results", result)
    archive.match("gates", renewal(result))
    print("R76: three-world withdrawal and renewal controls matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
