"""
Output paths shared by train.py, eval_sweep.py and plots.py.

Layout under --out_root: runs/<name>/, results/, figures/, data/.
"""
import os


def resolve(out_root: str, path: str) -> str:
    """A relative path lives under out_root; an absolute path is used as is."""
    return path if os.path.isabs(path) else os.path.join(out_root, path)


def data_dir(out_root: str, data_root=None) -> str:
    """Dataset folder: --data_root if given, else <out_root>/data."""
    return data_root if data_root is not None else os.path.join(out_root, "data")
