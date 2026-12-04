"""Backends are loaded only when requested; importing this package needs no GPU."""


class UnsupportedError(ValueError):
    """A requested combination is explicitly outside the backend contract."""


def __getattr__(name):
    if name == "FlagSparseBackend":
        from .flagsparse_backend import FlagSparseBackend
        return FlagSparseBackend
    if name == "TorchBackend":
        from .torch_backend import TorchBackend
        return TorchBackend
    raise AttributeError(name)


__all__ = ["UnsupportedError", "FlagSparseBackend", "TorchBackend"]
