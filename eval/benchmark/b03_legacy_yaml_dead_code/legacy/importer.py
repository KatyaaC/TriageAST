import yaml


def import_legacy(path):
    # kept for the 2019 migration; nothing calls this anymore
    with open(path) as f:
        return yaml.full_load(f)
