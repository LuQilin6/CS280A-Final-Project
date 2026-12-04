import pytest

from animal_vision.core.profiles import AnimalProfile, MissingParameter, ProfileError


@pytest.mark.parametrize("name", ["human", "dog", "brown_rat"])
def test_builtin_profiles_load_and_validate(name):
    p = AnimalProfile.load_builtin(name)
    assert p.species == name
    assert p.validate() == []  # FOV + blind area = 360 for all three


def test_dog_values_match_the_pdf():
    d = AnimalProfile.load_builtin("dog")
    assert d.get("geometry.total_horizontal_fov_deg") == 250
    assert d.get("spatial_vision.acuity_cpd") == 8.3
    assert d.get("spectral_vision.receptor_peaks_nm") == [431, 555]
    assert d.get("temporal_vision.flicker_fusion_hz") == 78


def test_null_means_missing_not_zero():
    d = AnimalProfile.load_builtin("dog")
    assert d.get("lighting.relative_night_sensitivity") is None
    with pytest.raises(MissingParameter, match="relative_night_sensitivity"):
        d.require("lighting.relative_night_sensitivity")


def test_provenance_kinds():
    d = AnimalProfile.load_builtin("dog")
    assert d.kind("spatial_vision.acuity_cpd") == "reported"
    assert d.kind("rendering.vertical_fov_deg") == "assumed"
    assert d.kind("no.such.field") == "unknown"
    assert "rendering.vertical_fov_deg" in d.assumed_fields()


def test_receptor_count_mismatch_is_an_error():
    raw = {"species": "x", "spectral_vision": {"receptor_count": 3, "receptor_peaks_nm": [430, 555]}}
    with pytest.raises(ProfileError):
        AnimalProfile.from_dict(raw)


def test_unknown_section_is_an_error():
    with pytest.raises(ProfileError):
        AnimalProfile.from_dict({"species": "x", "bogus": {}})
