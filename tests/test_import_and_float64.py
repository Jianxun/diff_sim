import importlib


def test_package_imports():
    mod = importlib.import_module("diff_sim")
    assert hasattr(mod, "is_float64_enabled")


def test_float64_enabled_flag():
    mod = importlib.import_module("diff_sim")
    assert mod.is_float64_enabled() is True

