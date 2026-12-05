"""Caption-only event time-window planner.

Reads only the whole caption, the parser's event list and the target total length T, and samples, in text order, a
half-open window [s, e) per event (gaps and overlaps allowed; the sequence need not be covered). Training target = the
semantic windows the frozen Judge gives on the GT motion of the non-mirrored training rows; events without a GT window are inputs but carry no loss. Inference reads no window.
"""
