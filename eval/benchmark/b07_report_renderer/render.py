import sys

from jinja2 import BaseLoader, Environment

TEMPLATE = "<h1>Report for {{ name }}</h1><p>{{ body }}</p>"


def render(name, body):
    env = Environment(loader=BaseLoader(), autoescape=True)
    return env.from_string(TEMPLATE).render(name=name, body=body)


if __name__ == "__main__":
    print(render(sys.argv[1], sys.argv[2]))
