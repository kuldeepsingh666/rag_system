"""Shapes shared by the pipeline, the API and the language model."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Tuning(BaseModel):
    """How documents are split and searched."""

    chunk_chars: int = Field(default=800, ge=200, le=8000)
    chunk_overlap_chars: int = Field(default=150, ge=0)
    top_k: int = Field(default=6, ge=1, le=20)
    candidates: int = Field(default=30, ge=5, le=200)


class ModelInfo(BaseModel):
    id: str
    name: str
    provider: str


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class Document(BaseModel):
    id: str
    name: str
    title: str
    characters: int
    chunks: int
    scanned_pages: list[int] = []  # read by what they look like, so letters can be wrong
    unread_pages: list[int] = []  # no text could be read
    created_at: datetime


class Passage(BaseModel):
    """A chunk returned by search. `start` and `end` are offsets into the document's text."""

    number: int
    document_id: str
    document: str
    title: str
    text: str
    start: int
    end: int
    score: float


class Citation(BaseModel):
    """A quote found word for word in the document, at `start` to `end`."""

    passage: int
    document_id: str
    document: str
    quote: str
    start: int
    end: int


class Statement(BaseModel):
    text: str
    citations: list[Citation]


class Answer(BaseModel):
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    statements: list[Statement]
    passages: list[Passage]
    searches: list[str]
    removed_statements: int
    model: str
    usage: Usage
    seconds: float


# What the language model must return. These become a strict JSON schema, so every
# field is required and nothing extra is allowed.


class DraftCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passage: int
    quote: str


class DraftStatement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    citations: list[DraftCitation]


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answerable: bool
    statements: list[DraftStatement]


class SearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    searches: list[str]
