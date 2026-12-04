"""Module interface and sequential pipeline with per-module toggles."""
from __future__ import annotations

from typing import Iterable

import numpy as np

from .context import ProcessingContext, VisionFrame
from .profiles import MissingParameter


class VisionModule:
    """One independently testable processing step.

    Subclasses set ``name`` and ``requires`` (profile paths that must be
    non-null) and implement ``__call__(frame, ctx) -> frame``. A module only
    touches the frame fields it documents, so modules can be reordered,
    disabled, or reused across species.
    """

    name: str = "module"
    requires: tuple[str, ...] = ()

    def missing(self, ctx: ProcessingContext) -> list[str]:
        return [p for p in self.requires if ctx.profile.get(p) is None]

    def __call__(self, frame: VisionFrame, ctx: ProcessingContext) -> VisionFrame:  # pragma: no cover
        raise NotImplementedError


class Pipeline:
    def __init__(self, modules: Iterable[VisionModule]):
        self.modules = list(modules)

    @property
    def names(self) -> list[str]:
        return [m.name for m in self.modules]

    def active(self, disabled: Iterable[str] = ()) -> list[VisionModule]:
        disabled = set(disabled)
        unknown = disabled - set(self.names)
        if unknown:
            raise ValueError(f"cannot disable unknown modules {sorted(unknown)}; available: {self.names}")
        return [m for m in self.modules if m.name not in disabled]

    def validate(self, ctx: ProcessingContext, disabled: Iterable[str] = ()) -> None:
        problems = [f"{m.name} needs {p}" for m in self.active(disabled) for p in m.missing(ctx)]
        if problems:
            raise MissingParameter(f"{ctx.profile.species}: " + "; ".join(problems))

    def run(
        self,
        source_linear: np.ndarray,
        ctx: ProcessingContext,
        disabled: Iterable[str] = (),
    ) -> VisionFrame:
        frame = VisionFrame(
            source=source_linear,
            keep_stages=bool(ctx.options.get("save_stages", False)),
        )
        for module in self.active(disabled):
            frame = module(frame, ctx)
        return frame
