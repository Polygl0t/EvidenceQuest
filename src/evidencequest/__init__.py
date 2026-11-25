"""EvidenceQuest — Task Weaving for Evidence-Grounded Agent Challenges.

Evaluation harness for the Portuguese (pt-BR) EvidenceQuest benchmark. The
harness runs a smolagents `CodeAgent` against the benchmark tasks and scores
its final answers.

The package is deliberately light to import: the heavy machinery (`smolagents`,
`datasets`, `transformers`, ...) lives in :mod:`evidencequest.utils` and is
only imported when a run actually starts. See :mod:`evidencequest.run_eval` for
the CLI entry point.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
