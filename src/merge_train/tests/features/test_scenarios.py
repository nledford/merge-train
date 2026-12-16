"""Binds every .feature file in this folder to the steps in conftest.py."""

from pytest_bdd import scenarios

scenarios(".")
