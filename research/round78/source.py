"""R78 public input lock. Use R75's two projections without re-partitioning."""
from research.round75 import source as prior


PINS = {
    "HUN": (348, 4569, 154, 75, "e", "a84b486b094f7bd82053530bfca129cca81be06b665c43620959f350589058dc"),
    "IRL": (372, 4118, 149, 75, "", "5f48db332488d01c876befa8735c528b387bb084ee088b41e47975a37411ede9"),
    "PRT": (620, 3377, 156, 75, "e", "80e02b06a7507600c6e151bf9cd0ae2d37feebcea7ba0d5f9b25ba0e1cb6e483"),
}


def build(folder, dest, country):
    return prior.build(folder, dest, country, pins=PINS)
