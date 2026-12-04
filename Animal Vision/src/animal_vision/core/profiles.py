"""Animal profiles: YAML in, validated nested dict out.

Unknown values are ``null`` in the YAML and ``None`` here. They are never
silently replaced with invented numbers; a module that needs one calls
``profile.require(path)`` and gets a clear ``MissingParameter`` error.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SECTIONS = (
    "geometry",
    "spectral_vision",
    "spatial_vision",
    "temporal_vision",
    "lighting",
    "eye_structure",
    "rendering",
)


class MissingParameter(KeyError):
    """A required profile parameter is null or absent."""

    def __str__(self) -> str:  # KeyError would wrap the message in quotes
        return str(self.args[0])


class ProfileError(ValueError):
    """The profile file is malformed."""


def config_dir() -> Path:
    env = os.environ.get("ANIMAL_VISION_CONFIG_DIR")
    if env:
        return Path(env)
    # <repo>/src/animal_vision/core/profiles.py -> <repo>/configs
    return Path(__file__).resolve().parents[3] / "configs"


@dataclass
class AnimalProfile:
    species: str
    common_name: str
    data: dict[str, dict[str, Any]]
    provenance: dict[str, Any] = field(default_factory=dict)

    # -- access ---------------------------------------------------------
    def get(self, path: str, default: Any = None) -> Any:
        """Dotted lookup, e.g. ``geometry.total_horizontal_fov_deg``.

        Returns ``default`` if any part is missing or the value is null.
        """
        cur: Any = self.data
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return default if cur is None else cur

    def require(self, path: str) -> Any:
        value = self.get(path)
        if value is None:
            raise MissingParameter(
                f"{self.species}: required parameter '{path}' is null or missing "
                f"(supply it in the profile or disable the module that needs it)"
            )
        return value

    def kind(self, path: str) -> str:
        """Provenance kind of a field: reported / derived / assumed / unknown."""
        info = self.provenance.get("fields", {}).get(path)
        return info.get("kind", "unknown") if info else "unknown"

    def assumed_fields(self) -> list[str]:
        return sorted(
            p for p, info in self.provenance.get("fields", {}).items() if info.get("kind") == "assumed"
        )

    # -- validation -----------------------------------------------------
    def validate(self) -> list[str]:
        """Return a list of warnings. Raises ProfileError for hard errors."""
        warnings: list[str] = []
        unknown = set(self.data) - set(SECTIONS)
        if unknown:
            raise ProfileError(f"{self.species}: unknown sections {sorted(unknown)}")

        peaks = self.get("spectral_vision.receptor_peaks_nm")
        count = self.get("spectral_vision.receptor_count")
        if peaks is not None and count is not None and len(peaks) != count:
            raise ProfileError(
                f"{self.species}: receptor_count={count} but {len(peaks)} peaks listed"
            )
        names = self.get("spectral_vision.receptor_names")
        if names is not None and peaks is not None and len(names) != len(peaks):
            raise ProfileError(f"{self.species}: receptor_names and receptor_peaks_nm differ in length")

        fov = self.get("geometry.total_horizontal_fov_deg")
        blind = self.get("geometry.rear_blind_area_deg")
        overlap = self.get("geometry.binocular_overlap_deg")
        if fov is not None and blind is not None and abs(fov + blind - 360) > 5:
            warnings.append(f"{self.species}: FOV {fov} + blind area {blind} != 360")
        if fov is not None and overlap is not None and overlap > fov:
            raise ProfileError(f"{self.species}: binocular overlap exceeds total FOV")
        return warnings

    # -- loading --------------------------------------------------------
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AnimalProfile":
        if "species" not in raw:
            raise ProfileError("profile has no 'species' key")
        data = {k: (raw.get(k) or {}) for k in SECTIONS if k in raw}
        extra = set(raw) - set(SECTIONS) - {"species", "common_name", "provenance"}
        if extra:
            raise ProfileError(f"{raw['species']}: unknown top-level keys {sorted(extra)}")
        prof = cls(
            species=raw["species"],
            common_name=raw.get("common_name", raw["species"]),
            data=data,
            provenance=raw.get("provenance") or {},
        )
        prof.validate()
        return prof

    @classmethod
    def load(cls, path: str | Path) -> "AnimalProfile":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))

    @classmethod
    def load_builtin(cls, name: str) -> "AnimalProfile":
        path = config_dir() / "animals" / f"{name}.yaml"
        if not path.exists():
            available = sorted(p.stem for p in (config_dir() / "animals").glob("*.yaml"))
            raise FileNotFoundError(f"no profile '{name}' (available: {available})")
        return cls.load(path)
