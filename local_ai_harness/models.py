from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"] | str
    content: str | list[Any] | None = ""

    model_config = ConfigDict(extra="allow")


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = True
    temperature: float | None = None
    max_tokens: int | None = None
    context_files: list[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="allow")


class EmbeddingsRequest(BaseModel):
    model: str | None = None
    input: str | list[str]
    encoding_format: str | None = "float"

    model_config = ConfigDict(extra="allow")


class ResponsesRequest(BaseModel):
    model: str | None = None
    instructions: str | None = None
    tools: list[Any] | None = None
    input: str | list[Any] | None = None
    stream: bool = False

    model_config = ConfigDict(extra="allow")


class MessagesRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    system: str | list[Any] | None = None
    max_tokens: int | None = None
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: list[str] | None = None

    model_config = ConfigDict(extra="allow")


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    stop: str | list[str] | None = None

    model_config = ConfigDict(extra="allow")


class ProjectCreateRequest(BaseModel):
    project_id: str | None = None
    root_path: str | None = None
    memory_summary: str = ""


class ProjectMemoryUpdate(BaseModel):
    memory_summary: str


class ConversationMemoryUpdate(BaseModel):
    memory_summary: str


class ConversationCreateRequest(BaseModel):
    project_id: str
    conversation_id: str | None = None


class DebugContextRequest(BaseModel):
    project_id: str | None = None
    conversation_id: str | None = None
    messages: list[ChatMessage] = Field(default_factory=list)
    context_files: list[str] = Field(default_factory=list)
