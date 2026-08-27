"""Shared KuaiRand data-directory resolution."""
import os

def resolve_data_dir(cli_value=None, project_root=None):
    root = project_root or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    value = cli_value or os.environ.get("KUAIRAND_DATA_DIR")
    return os.path.abspath(value or os.path.join(root, "kuairand-starter-kit", "KuaiRand-Pure", "data"))
