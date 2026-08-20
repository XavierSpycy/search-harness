"""SearchGym-style synthetic data pipeline (clean-room reimplementation).

Generates a closed-loop synthetic QA world: schema-driven knowledge
graph -> LLM wiki documents -> verifiability-filtered edges -> simple
and complex (parallel/combo) reasoning paths -> QA verbalization.
See SearchGym, arXiv:2601.14615.
"""

from experiments.searchgym_pipeline.pipeline import SCALES, run_pipeline

__all__ = ["SCALES", "run_pipeline"]
