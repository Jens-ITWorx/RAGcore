"""Versioned evaluation datasets, a deterministic runner and stored results."""

from .fixture_retriever import FixtureCorpusRetriever
from .loader import load_dataset
from .models import (
    MAX_CASES_PER_DATASET,
    MAX_EXPECTED_CHUNK_IDS,
    MAX_EXPECTED_DOCUMENT_IDS,
    MAX_FORBIDDEN_CLAIMS,
    MAX_REQUIRED_FACTS,
    MAX_RETRIEVED_PER_CASE,
    MAX_SPACE_IDS,
    MAX_TAGS,
    AnswerabilityStatus,
    CaseResult,
    EvaluationCase,
    EvaluationDataset,
    EvaluationDatasetError,
    EvaluationRun,
    RetrievalRunProfile,
)
from .ports import EvaluationRetriever
from .runner import EvaluationRunner
from .store import JsonEvaluationRunStore

__all__ = [
    "MAX_CASES_PER_DATASET",
    "MAX_EXPECTED_CHUNK_IDS",
    "MAX_EXPECTED_DOCUMENT_IDS",
    "MAX_FORBIDDEN_CLAIMS",
    "MAX_REQUIRED_FACTS",
    "MAX_RETRIEVED_PER_CASE",
    "MAX_SPACE_IDS",
    "MAX_TAGS",
    "AnswerabilityStatus",
    "CaseResult",
    "EvaluationCase",
    "EvaluationDataset",
    "EvaluationDatasetError",
    "EvaluationRetriever",
    "EvaluationRun",
    "EvaluationRunner",
    "FixtureCorpusRetriever",
    "JsonEvaluationRunStore",
    "RetrievalRunProfile",
    "load_dataset",
]
