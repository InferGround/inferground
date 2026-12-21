"""Test-wide settings."""

import os

# The self-tests record a reference and judge against it in one temporary baseline tree
# (TESTKIT_BASELINES), so `testkit baseline` writes that tree, not <out>/baselines; a test of the
# default sets the variable itself.
os.environ["TESTKIT_BASELINE_TO_OUT"] = "0"
# CPU self-tests never query the GPU driver: the machine's GPUs may be busy with other jobs, and nvidia-smi can
# then block well past its timeout (inherited by every testkit run the tests start)
os.environ["TESTKIT_NO_NVIDIA_SMI"] = "1"
