"""Compatibility imports for the shared Crux DTX package."""

from crux_client.set_def_parser import (
    ParsedSetDef,
    SetDefSlot,
    parse_set_def_bytes,
    parse_set_def_text,
)

__all__ = [
    "ParsedSetDef",
    "SetDefSlot",
    "parse_set_def_bytes",
    "parse_set_def_text",
]
