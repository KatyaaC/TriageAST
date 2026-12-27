import requests

from .compat import yaml_load


class ConfigService:
    def __init__(self):
        self.session = requests.Session()

    def parse(self, raw: str):
        data = self._load(raw)
        return data

    def _load(self, raw: str):
        return yaml_load(raw)

    def fetch(self, url: str):
        # never called from a route
        return self.session.get(url)
