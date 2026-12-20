"""Configuration: package defaults merged with an optional user YAML file."""
import copy, os
import yaml

DEFAULT = os.path.join(os.path.dirname(__file__), 'default.yaml')


def _merge(a, b):
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(a.get(k), dict): _merge(a[k], v)
        else: a[k] = v
    return a


def load(path=None):
    cfg = yaml.safe_load(open(DEFAULT))
    if path: _merge(cfg, yaml.safe_load(open(path)))
    return copy.deepcopy(cfg)
