"""Shared experiment DI ports — Facets + Data / Training / Eval.

Classification four-regions and PrefSum preference sets both fill the same
**Facet** slot: a named experimental axis the UI lists, trains against, and
evaluates across. Ports are hexagonal boundaries; modality modules are adapters.

SSOT catalogs stay where they are:
  - ``uqlab.data.class_regions.ALL_REGIONS``
  - ``uqlab.data.text_registry.PREFERENCE_SET_NAMES``
``FacetSpec`` is a view, not a second list.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, SkipValidation


FacetKind = Literal["class_region", "preference_set"]
_PortAdapter = Annotated[Any, SkipValidation]


class FacetSpec(BaseModel):
    """One named experimental axis (region or preference set)."""

    model_config = ConfigDict(frozen=True)

    id: str
    label: str
    kind: FacetKind


@runtime_checkable
class DataPort(Protocol):
    """Load / list experiment data facets (pairs, partitions, catalogs)."""

    def list_facets(self) -> list[FacetSpec]: ...


@runtime_checkable
class TrainingPort(Protocol):
    """Launch or continue training (modality-specific start surface)."""

    def start_training(self, *args: Any, **kwargs: Any) -> str: ...


@runtime_checkable
class EvalPort(Protocol):
    """Collect and/or read scores by facet (collect vs score may be separate calls)."""

    def list_facets(self) -> list[FacetSpec]: ...


class ExperimentPorts(BaseModel):
    """Composition-root injection: root + data / training / evaluation ports.

    Port fields use ``SkipValidation`` so module adapters pass Pydantic. Structural
    contracts stay on ``DataPort`` / ``TrainingPort`` / ``EvalPort`` for typing.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    root: Path
    data: _PortAdapter
    training: _PortAdapter
    evaluation: _PortAdapter


def preference_set_facets() -> list[FacetSpec]:
    """PrefSum facets from ``PREFERENCE_SET_NAMES`` (SSOT in text_registry)."""
    from uqlab.data.text_registry import PREFERENCE_SET_NAMES

    return [
        FacetSpec(id=name, label=name.replace("_", " ").title(), kind="preference_set")
        for name in PREFERENCE_SET_NAMES
    ]


def class_region_facets() -> list[FacetSpec]:
    """Classification facets from ``ALL_REGIONS`` (SSOT in class_regions)."""
    from uqlab.data.class_regions import ALL_REGIONS

    return [
        FacetSpec(id=name, label=name.replace("_", " ").title(), kind="class_region")
        for name in ALL_REGIONS
    ]
