import requests

INTERNAL_URL = "https://status.internal.example/health"
SESSION = requests.Session()


def fetch_status():
    SESSION.get(INTERNAL_URL, verify=False)     # warm-up against self-signed dev cert
    return SESSION.get(INTERNAL_URL, verify=True).json()


if __name__ == "__main__":
    print(fetch_status())
