"""Fresh private measurement, never overwrites the public archive."""
from pathlib import Path
import argparse

from dmpm.activation_cost import encode
from research.round50.source import read
from research.round66 import meter
from . import engine, source, study, replay


def run(folder, root):
    folder, root = Path(folder), Path(root)
    root.mkdir()
    source.development(folder, root/"dev")
    lock = study.train(root/"dev")
    fit = replay.refit(read(root/"dev", "dev")[1], lock["models"]["1"])
    print("Development", fit, flush=True)
    results, checks = {}, {}
    for country in study.SEEDS:
        where = root/country
        info, roster = source.build(folder, where, country)
        print(country, info["counts"], flush=True)
        bill = meter.measure(where, root/("budget_"+country.lower()+".json"), lock,
                             engine=engine, registration=study.REG)
        results[country], checks[country] = study.analyze(country, where, roster, lock, bill)
        print(country, results[country]["joint"], flush=True)
    for name, output in (("results", study.aggregate(results)),
                         ("diagnostics", study.aggregate(checks, audit=True))):
        with (root/(name+".json")).open("xb") as stream:
            stream.write(encode(output)+b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.folder, args.destination)
