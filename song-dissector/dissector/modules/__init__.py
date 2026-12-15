"""Analysis modules. Importing this package registers every module with dissector.core.REGISTRY."""
from importlib import import_module

MODULES = ["preprocess", "tempo"]
for _m in MODULES:
    import_module(f"{__name__}.{_m}")
