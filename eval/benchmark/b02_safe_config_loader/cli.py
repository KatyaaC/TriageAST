import sys

import yaml


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    print(load(sys.argv[1]))
