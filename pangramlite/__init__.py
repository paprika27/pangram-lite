"""pangram-lite: an open, local, explainable analog of Pangram-style AI-text analysis.

One pipeline instead of five half-connected scripts:

    ingest -> segment -> detect (pluggable) -> features -> explain -> report / web UI

The detectors answer "whether"; the feature layer answers "why exactly";
the explain layer turns both into per-sentence reasons a human can act on.
"""

__version__ = "0.1.0"
