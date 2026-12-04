"""The standard module order shared by every species."""
from __future__ import annotations

from .core.pipeline import Pipeline
from .geometry.fov import CanvasProjection, FovOverlay
from .spatial.acuity import VariableAcuity
from .spatial.compound_eye import CompoundEye
from .spectral.color import DisplayMapping, ReceptorResponse


def build_pipeline() -> Pipeline:
    # projection -> receptors -> acuity | compound_eye -> display -> overlay
    # Acuity runs on receptor signals (before false-colour display mapping).
    return Pipeline([CanvasProjection(), ReceptorResponse(), VariableAcuity(), CompoundEye(), DisplayMapping(), FovOverlay()])
