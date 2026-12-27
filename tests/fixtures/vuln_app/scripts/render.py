import sys

import jinja2


def render(template: str) -> str:
    return jinja2.Template(template).render()


if __name__ == "__main__":
    print(render(sys.argv[1]))
