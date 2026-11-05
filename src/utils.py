"""Small shared helpers used everywhere.

TODO:
- load_config(path="config.yaml") -> dict : read config.yaml with pyyaml.
- set_seed(seed) : set random, numpy and torch seeds so runs can be repeated.
- save_json(obj, path) / load_json(path) : used to store metrics in results/metrics/.
- get_logger(name) : simple logging setup (prints time + message).
"""


def load_config(path="config.yaml"):
    raise NotImplementedError


def set_seed(seed):
    raise NotImplementedError


def save_json(obj, path):
    raise NotImplementedError


def load_json(path):
    raise NotImplementedError


def get_logger(name):
    raise NotImplementedError
