"""R73 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import meter, store

REG = "60dff4a99227d5f8bedbbb39e7bc02f8c6df0b7f"
PINS = {
    "research/round73/PROTOCOL.md": "9e68d4add20af8d94708cb4b1bac747cd4c51317414d5773e1f1c7d5b2d7ba20",
    "research/round73/__init__.py": "b0d15e0daa529b440c7b4add35fd1d7e6d041fadba2027f7eccbec1a6cc9c53b",
    "research/round73/meter.py": "00da2f7c397ec4a88877957d545131c4d19fff105184675149c6bccc8da69358",
    "research/round73/store.py": "fe5af564bc5c1b72f594d449bc76e49735e9cd6a6fcaad183b5c99f155c9a0bf",
    "tests/test_r73_meter.py": "bc02aded9aacd53f31c9b34536554bf3f3ac15ede3231d558b7ea25065bfd413",
    "tests/test_r73_store.py": "c9999b2b2cc50f2474bc2d72e70637362f0e6d36d5c22dccc0f1bfa3b38ae5fa",
    "research/round73/budget.json": "520ad60bd9fb2f8c809779326912d917ccf64e39408f1963750d8f9d85a20cdf",
    "research/round73/results.json": "3d92c881abfc8740927bd3b06527d87ccb6ec0399aa1084e8383437b4b787d47",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def check(r):
    n = len(store.FRESH)
    op = r["operations"]
    if (r["seeds"] != list(store.FRESH) or r["cleaned"] != n
            or r["max_ticks"] > r["budget_ticks"] or
            r["commands"] != sum(r["committed"].values()) or
            r["committed"]["query"] != r["queries"] or
            op["crash_before"] != n or op["crash_after"] != n or op["retry"] != 2*n
            or op["blocked_revision"] != 4*n or op["rejected"] != 3*n):
        raise ValueError("transaction or lifetime charge mismatch")
    return True


def run():
    archive.check()
    bill = archive.load("budget")
    meter.verify(bill, REG, fresh=True)
    check(bill["report"])
    archive.match("results", bill["report"])
    print("R73: 10 SQLite fault receipts and oracle state totals verified offline. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
