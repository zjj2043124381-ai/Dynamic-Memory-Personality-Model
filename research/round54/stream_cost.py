"""Secondary meter. All arms, including controls, use the streaming backend."""
import sys

from dmpm import stop_memory
from .cost import worker


if __name__ == '__main__':
    worker(*sys.argv[1:], engine=stop_memory)
