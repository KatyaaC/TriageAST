import os
import sys

import requests


def notify(url, event):
    auth = (os.environ["HOOK_USER"], os.environ["HOOK_TOKEN"])
    return requests.post(url, json={"event": event}, auth=auth, timeout=10)


if __name__ == "__main__":
    notify(sys.argv[1], sys.argv[2])
