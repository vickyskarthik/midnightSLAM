"""Configuration: package defaults merged with an optional user YAML file."""
import copy, os
import yaml

DEFAULT = os.path.join(os.path.dirname(__file__), 'default.yaml')


def _merge(a, b):
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(a.get(k), dict): _merge(a[k], v)
        else: a[k] = v
    return a


PRESETS = os.path.join(os.path.dirname(__file__), 'presets')


def resolve(path):
    """A YAML path, or the name of a bundled preset (e.g. 'indoor')."""
    if path and not os.path.exists(path) and os.path.exists(os.path.join(PRESETS, f'{path}.yaml')):
        return os.path.join(PRESETS, f'{path}.yaml')
    return path


def load(path=None):
    cfg = yaml.safe_load(open(DEFAULT))
    path = resolve(path)
    if path: _merge(cfg, yaml.safe_load(open(path)))
    return copy.deepcopy(cfg)
