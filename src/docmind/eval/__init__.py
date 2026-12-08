"""Evaluation harness: golden Q&A set, retrieval metrics, LLM-judge metrics, ablations."""

from docmind.eval.golden import GoldenItem, is_relevant, load_golden

__all__ = ["GoldenItem", "is_relevant", "load_golden"]
