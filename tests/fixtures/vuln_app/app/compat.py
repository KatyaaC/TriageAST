# Thin shim that hides the vulnerable sink behind a local name.
from yaml import load as yaml_load  # CVE-2020-1747: full_load/load RCE in PyYAML < 5.3.1
