import json
import sys


def main(path):
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    main(sys.argv[1])
