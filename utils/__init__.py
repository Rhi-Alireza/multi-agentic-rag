"""Shared utilities module for Multi-Agent RAG System."""

from .utils import load_config, new_uuid, reduce_docs, config
from .prompt import (
    ROUTER_SYSTEM_PROMPT,
    GENERAL_SYSTEM_PROMPT,
    MORE_INFO_SYSTEM_PROMPT,
    RESPONSE_SYSTEM_PROMPT,
    CHECK_HALLUCINATIONS,
)

__all__ = [
    "load_config",
    "new_uuid",
    "reduce_docs",
    "config",
    "ROUTER_SYSTEM_PROMPT",
    "GENERAL_SYSTEM_PROMPT",
    "MORE_INFO_SYSTEM_PROMPT",
    "RESPONSE_SYSTEM_PROMPT",
    "CHECK_HALLUCINATIONS",
]