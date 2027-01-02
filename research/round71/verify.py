"""R71 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from research.round66 import meter
from research.round68 import source, verify as prior
from . import crossover as x, lifecycle

REG = "60dff4a99227d5f8bedbbb39e7bc02f8c6df0b7f"
PINS = {
    "research/round71/PROTOCOL.md": "f759f2804d8382e13272edc60b5985ec6f6a4796b84b22a46fb02df6945cbe96",
    "research/round71/__init__.py": "f3cb178c8d24a6ad131654b05173f49e3910071baa0b6c46a37d7fa18e8dd368",
    "research/round71/crossover.py": "ef306faaedb7f64130e8d0c3ad5d350f61aa80cea1e229492b2d324fad87c477",
    "research/round71/fused.py": "5a11d7775e3af4a144a4cc507f204afdb810bf7b117e632063b0894b47de6421",
    "research/round71/lifecycle.py": "0a321818fb7b819aaac922d96ff573574b63cc15accc3fb0582c361ba47be623",
    "tests/test_r71_crossover.py": "55235622a087c45ae18eab459dc2f7e2967811749885951972b26bbffa4e655d",
    "tests/test_r71_fused.py": "f6e2eb0a2225fa56581918a55fe10b26d1b538f2e56c953a5935dfdb5ff15910",
    "tests/test_r71_lifecycle.py": "6adb5899a45958bfd2650c583a7a06d1d2a6c65096c0d5b5d74b2509fd78a79d",
    "research/round71/results.json": "fcf29260d2150b137e049b8bb9f1c5cf2863e37d0ee512b9d21d834552affa30",
    "research/round71/refresh.json": "00fafb113d3e1d25b54a02bbb0c1b3b426189ab082d67d4689b77781d0dd464b",
    "research/round71/budget_jor.json": "67e594ce81f1a97c0ffba848442a84d0146995458f2094e40ee9fd143bab28b9",
    "research/round71/budget_kor.json": "f1ea94d4c225f592fafed0738ddf40ce8d026d6bf8e32a0810abd718ad44139c",
    "research/round71/budget_swe.json": "3b260315583a7a8ab8f269a3030279f1cf2bb3518585d4be78c8beb2a5e8ef96",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)

FIT = "a8bbe10039fc4b2b5f586bc78d6e2bc2fa7bf3edf88dacefd80eed7de4afbef2"


def run(folder=None):
    prior.check()
    archive.check()
    archive.match("refresh", lifecycle.report(lifecycle.FRESH))
    if folder is None:
        print("R71 public digests and refresh replay only. PARTIAL / BLOCKED.")
        return
    with TemporaryDirectory() as name:
        root = Path(name)
        source.development(folder, root/"dev")
        lock = x.train(root/"dev", REG)
        if meter.fingerprint(lock) != FIT:
            raise ValueError("changed R71 fit")
        panels = {}
        for country in source.PINS:
            loc = root/country
            source.build(folder, loc, country)
            key = "budget_"+country.lower()
            panels[country] = x.analysis(loc, lock, country, archive.load(key), REG,
                                          PINS["research/round71/"+key+".json"])
            print(country, "all probabilities, fit, scores and nine-arm prices verified", flush=True)
        archive.match("results", x.aggregate(panels))
    print("R71: paired legacy and optimized replay. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", nargs="?", type=Path)
    run(cli.parse_args().folder)
