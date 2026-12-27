import sys

from requests.utils import extract_zipped_paths


def resolve_bundle(path):
    return extract_zipped_paths(path)


if __name__ == "__main__":
    print(resolve_bundle(sys.argv[1]))
