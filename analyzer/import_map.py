"""
analyzer/import_map.py — import name ↔ PyPI distribution knowledge.

OSV/GHSA advisories key on the *distribution* ("PyYAML"); code imports the
*module* ("yaml"). Most packages share a name after PEP 503 normalisation, so
this table only lists the ones that don't. Keys are import paths (dotted for
namespace packages), values are candidate distributions in priority order.

Sources of truth, in the order dependencies.py consults them:
  1. this curated table          (deterministic, reviewed, works offline)
  2. namespace-package rules     (google.cloud.X, azure.X.Y, ...)
  3. importlib.metadata of the   (big coverage in Colab, but reflects the
     analyzer's own environment)  analyzer's env, not the target repo's)
  4. identity + prefix variants  (requests -> requests, magic -> python-magic)
"""

from __future__ import annotations

from collections import defaultdict

IMPORT_TO_DISTS: dict[str, tuple[str, ...]] = {
    # --- serialisation / parsing (heavy CVE traffic) ---
    "yaml": ("PyYAML",),
    "ruamel.yaml": ("ruamel.yaml",),
    "bs4": ("beautifulsoup4",),
    "lxml": ("lxml",),
    "defusedxml": ("defusedxml",),
    "markdown": ("Markdown",),
    "docx": ("python-docx",),
    "pptx": ("python-pptx",),
    "fitz": ("PyMuPDF",),
    "pypdf": ("pypdf",),
    "PyPDF2": ("PyPDF2",),
    "multipart": ("python-multipart",),
    "magic": ("python-magic",),
    "dateutil": ("python-dateutil",),
    "dotenv": ("python-dotenv",),
    "slugify": ("python-slugify",),
    "toml": ("toml",),
    "attr": ("attrs",),
    # --- crypto / auth ---
    "jwt": ("PyJWT", "python-jwt", "jwt"),
    "jose": ("python-jose",),
    "Crypto": ("pycryptodome", "pycrypto"),
    "Cryptodome": ("pycryptodomex",),
    "OpenSSL": ("pyOpenSSL",),
    "nacl": ("PyNaCl",),
    "ldap": ("python-ldap",),
    "saml2": ("pysaml2",),
    "onelogin": ("python3-saml",),
    "itsdangerous": ("itsdangerous",),
    # --- imaging / ML / scientific ---
    "PIL": ("Pillow", "PIL"),
    "cv2": ("opencv-python", "opencv-python-headless",
            "opencv-contrib-python", "opencv-contrib-python-headless"),
    "sklearn": ("scikit-learn",),
    "skimage": ("scikit-image",),
    "faiss": ("faiss-cpu", "faiss-gpu"),
    "mpl_toolkits": ("matplotlib",),
    "Levenshtein": ("Levenshtein", "python-Levenshtein"),
    "tensorflow": ("tensorflow", "tensorflow-cpu", "tensorflow-gpu"),
    # --- databases / messaging ---
    "MySQLdb": ("mysqlclient",),
    "psycopg2": ("psycopg2", "psycopg2-binary"),
    "psycopg": ("psycopg", "psycopg-binary"),
    "zmq": ("pyzmq",),
    "kafka": ("kafka-python",),
    "redis": ("redis",),
    "pymongo": ("pymongo",),
    "bson": ("pymongo",),
    "gridfs": ("pymongo",),
    # --- web / networking ---
    "socketio": ("python-socketio",),
    "engineio": ("python-engineio",),
    "websocket": ("websocket-client",),
    "telegram": ("python-telegram-bot",),
    "discord": ("discord.py",),
    "git": ("GitPython",),
    "serial": ("pyserial",),
    "usb": ("pyusb",),
    "jinja2": ("Jinja2",),
    "werkzeug": ("Werkzeug",),
    "flask_cors": ("Flask-Cors",),
    "flask_sqlalchemy": ("Flask-SQLAlchemy",),
    "flask_login": ("Flask-Login",),
    "flask_wtf": ("Flask-WTF",),
    "rest_framework": ("djangorestframework",),
    "corsheaders": ("django-cors-headers",),
    "debug_toolbar": ("django-debug-toolbar",),
    # --- platform / tooling ---
    "pkg_resources": ("setuptools",),
    "setuptools": ("setuptools",),
    "win32api": ("pywin32",),
    "win32con": ("pywin32",),
    "pythoncom": ("pywin32",),
    "gi": ("PyGObject",),
    "wx": ("wxPython",),
    "Xlib": ("python-xlib",),
    "google.protobuf": ("protobuf",),
    "grpc": ("grpcio",),
    "googleapiclient": ("google-api-python-client",),
    "google.auth": ("google-auth",),
    "google.oauth2": ("google-auth",),
    "google.genai": ("google-genai",),
    "google.generativeai": ("google-generativeai",),
    "azure.identity": ("azure-identity",),
    "huggingface_hub": ("huggingface-hub",),
    "tree_sitter": ("tree-sitter",),
}


def namespace_candidates(module: str) -> list[str]:
    """Rules for PEP 420 namespace families where the dist name is derived from
    the import path: google.cloud.storage -> google-cloud-storage,
    azure.storage.blob -> azure-storage-blob, zope.interface -> zope.interface."""
    parts = module.split(".")
    top = parts[0]
    out: list[str] = []
    if top == "google" and len(parts) >= 3 and parts[1] == "cloud":
        out.append(f"google-cloud-{parts[2]}")
    elif top == "azure" and len(parts) >= 2:
        for n in range(len(parts), 1, -1):
            out.append("azure-" + "-".join(parts[1:n]))
    elif top in ("zope", "backports", "jaraco", "sphinxcontrib") and len(parts) >= 2:
        out.append(f"{top}.{parts[1]}")
    return out


def _build_reverse() -> dict[str, set[str]]:
    from packaging.utils import canonicalize_name

    rev: dict[str, set[str]] = defaultdict(set)
    for imp, dists in IMPORT_TO_DISTS.items():
        for d in dists:
            rev[canonicalize_name(d)].add(imp)
    return rev


DIST_TO_IMPORTS: dict[str, set[str]] = _build_reverse()
