"""Test-wide settings."""

import os

# The self-tests record a reference and judge against it in one temporary baseline tree
# (TESTKIT_BASELINES), so `testkit baseline` writes that tree, not <out>/baselines; a test of the
# default sets the variable itself.
os.environ["TESTKIT_BASELINE_TO_OUT"] = "0"
