"""tomllib on 3.11+, tomli on 3.10."""

try:
    import tomllib as _toml  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - python 3.10
    import tomli as _toml  # type: ignore[no-redef]


def load_path(path):
    with open(path, "rb") as fh:
        return _toml.load(fh)


def loads(text: str):
    return _toml.loads(text)
