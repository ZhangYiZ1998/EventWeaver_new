"""Copy of the official TMR source, github.com/Mathux/TMR @ 6d74688730d15d43b0a755ce2b0e1f2d76138fc1 (MIT, see LICENSE).

Changes from upstream: package-relative imports (temos.py, text.py); a fallback to the standard json module when orjson
is not installed (text.py); a memory check before the N x N retrieval matrices are built (tmr.py). Model, losses and
hyperparameters are unchanged; the other files are byte-identical to upstream.
"""
