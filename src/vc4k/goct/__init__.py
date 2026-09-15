"""Stage 0: reproduction harness for GOCT (the baseline).

Everything that exists only to run or decode GOCT's pretrained model lives here:
the package bridge, per-song preprocessing, the inference loop, and the token
renderer. Our own model never imports from this package.
"""
