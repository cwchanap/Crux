"""Immutable dataset pins and the input selection used by a particular experiment."""

from typing import Literal

from pydantic import Field, model_validator

from src.benchmark.recording_groups import Digest, Record, Split, Text


class DatasetPin(Record):
    repo_id: str = Field(pattern=r"^[a-zA-Z0-9_][\w.-]*/[a-zA-Z0-9_][\w.-]*$")
    repo_type: Literal["dataset"] = "dataset"
    commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    manifest_sha256: Digest
    reference_version: Literal["crux.excerpts/v1"] = "crux.excerpts/v1"


class DatasetRequest(Record):
    split: Split
    role: Literal["chart", "benchmark", "training"]
    view: Text

    @model_validator(mode="after")
    def check_role(self):
        if self.split == "test" or (self.role == "training" and self.split != "train"):
            raise ValueError("reserved test data or incompatible training split")
        if self.role == "benchmark" and self.split not in ("development", "validation"):
            raise ValueError("only development and validation can be benchmarked")
        return self


class DatasetUse(DatasetPin, DatasetRequest):
    cohort_sha256: Digest
    preprocessing_sha256: Digest

    def fields(self):
        return {"dataset_" + key: value for key, value in self.model_dump().items()}

    @classmethod
    def from_identity(cls, identity):
        fields = {
            k.removeprefix("dataset_"): v for k, v in identity.items() if k.startswith("dataset_")
        }
        if not fields:
            return None
        if fields.keys() != cls.model_fields.keys():
            raise ValueError("incomplete dataset identity")
        return cls.model_validate(fields)
