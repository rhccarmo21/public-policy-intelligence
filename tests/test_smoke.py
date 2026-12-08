"""Basic package import test."""

from importlib import import_module


def test_package_import():
    """Verify that the project package can be imported."""
    module = import_module("public_policy_intelligence")
    assert module.__name__ == "public_policy_intelligence"
