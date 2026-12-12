"""Recording-level allocation. Never replace an exposed holdout from a pinned release."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from src.benchmark.backend_identity import (
    canonical_json_bytes,
    require_sha256,
    sha256_hex,
    strict_json_loads,
)

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Split = Literal["development", "train", "validation", "test"]
SEED = "crux/oaf-pilot/v1"
PILOT = "oaf-final"
CONTROL = Path("docs/benchmark/recording-groups.json")


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)

    def content(self):
        return canonical_json_bytes(self.model_dump(mode="json"), trailing_newline=True)


class Allocation(Record):
    split: Split
    exposed: bool
    purpose: Text | None = None
    evidence: Text


def group_id(source_sha256):
    require_sha256(source_sha256, "source")
    return sha256_hex(("crux/recording/v1/" + source_sha256).encode())


def _order(group):
    return sha256_hex((SEED + "/" + group).encode())


class Control(Record):
    seed: Literal["crux/oaf-pilot/v1"] = SEED
    aliases: dict[Digest, Digest]
    groups: dict[Digest, Allocation]

    @model_validator(mode="after")
    def validate_groups(self):
        if (
            self.aliases.keys() & self.groups.keys()
            or not set(self.aliases.values()) <= self.groups.keys()
        ):
            raise ValueError("aliases must point directly to canonical groups")
        if any((entry.split == "test") != bool(entry.purpose) for entry in self.groups.values()):
            raise ValueError("only test groups have a reservation purpose")
        if len(self.pilot()) > 10:
            raise ValueError("too many pilot groups")
        return self

    def group(self, source):
        key = group_id(source)
        return self.aliases.get(key, key)

    def pilot(self):
        return sorted(
            (key for key, entry in self.groups.items() if entry.purpose == PILOT), key=_order
        )


def allocate(sources, *, fixed, exposed, aliases, reserved, evidence):
    """Bootstrap a new allocation only. Reuse current control for subsequent evaluations."""
    keys = set(sources)
    if not (
        set(fixed) | set(exposed) | set(aliases) | set(aliases.values())
    ) <= keys or aliases.keys() & set(aliases.values()):
        raise ValueError("unknown or chained recording alias or source")

    def canonical(source):
        return group_id(aliases.get(source, source))

    development = set(map(canonical, fixed))
    seen = set(map(canonical, exposed)) | development
    ordered = sorted(set(map(canonical, keys)), key=_order)
    if not reserved.keys() <= set(ordered) - seen or PILOT in reserved.values():
        raise ValueError("conflicting reservation")
    eligible = [g for g in ordered if g not in seen and g not in reserved]
    purposes = {**reserved, **dict.fromkeys(eligible[:10], PILOT)}
    entries = {}
    for i, key in enumerate(ordered):
        split = "validation" if i % 5 == 0 else "train"
        if key in development:
            split = "development"
        if key in purposes:
            split = "test"
        entries[key] = Allocation(
            split=split, exposed=key in seen, purpose=purposes.get(key), evidence=evidence
        )
    return Control(groups=entries, aliases={group_id(k): group_id(v) for k, v in aliases.items()})


def read_control(path):
    raw = path.read_bytes()
    return Control.model_validate(strict_json_loads(raw)), sha256_hex(raw)


def check_holdout(path, frozen):
    """Re-read the working control file for every reservation check or final evaluation."""
    current, revision = read_control(path)
    reason = None
    if not frozen:
        reason = "no_untouched_groups"
    elif current.pilot() != frozen:
        reason = "reservation_conflict"
    elif any(current.groups[g].exposed for g in frozen):
        reason = "exposed"
    return dict(allowed=reason is None, reason=reason, groups=list(frozen), revision=revision)
