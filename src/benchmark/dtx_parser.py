"""Compatibility imports for the shared Crux DTX package."""

from crux_client.dtx_parser import (
    HEADER_RE,
    LINE_RE,
    DtxBgmEvent,
    DtxBpmEvent,
    DtxEvent,
    ParsedDtxChart,
    decode_dtxmania_text,
    parse_dtx_bytes,
    parse_dtx_file,
    parse_dtx_text,
)

__all__ = [
    "DtxBgmEvent",
    "DtxBpmEvent",
    "DtxEvent",
    "HEADER_RE",
    "LINE_RE",
    "ParsedDtxChart",
    "decode_dtxmania_text",
    "parse_dtx_bytes",
    "parse_dtx_file",
    "parse_dtx_text",
]
