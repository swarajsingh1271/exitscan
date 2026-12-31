"""Parameter objects reject nonsense at construction, not halfway through a run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exitscan.config import (
    ContactParams,
    PipelineConfig,
    ProbeParams,
    SasaParams,
    ScoreWeights,
)


class TestSasaParams:
    def test_defaults_are_the_conventional_water_probe(self) -> None:
        params = SasaParams()
        assert params.probe_radius == pytest.approx(1.40)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"probe_radius": 0.0}, "probe_radius"),
            ({"probe_radius": -1.0}, "probe_radius"),
            ({"n_points": 4}, "n_points"),
        ],
    )
    def test_invalid_values_raise(self, kwargs: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            SasaParams(**kwargs)


class TestProbeParams:
    def test_max_length_shorter_than_the_first_atom_is_rejected(self) -> None:
        # Otherwise the probe grid is empty and every vector silently scores 0.
        with pytest.raises(ValueError, match="first_atom_distance"):
            ProbeParams(first_atom_distance=2.0, max_length=1.0)

    @pytest.mark.parametrize("angle", [0.0, -5.0, 90.1, 180.0])
    def test_cone_angle_must_be_a_half_angle(self, angle: float) -> None:
        with pytest.raises(ValueError, match="cone_half_angle_deg"):
            ProbeParams(cone_half_angle_deg=angle)

    def test_negative_clash_tolerance_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="clash_tolerance"):
            ProbeParams(clash_tolerance=-0.1)


class TestScoreWeights:
    def test_all_zero_weights_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least one weight"):
            ScoreWeights(exposure=0.0, depth=0.0, openness=0.0)

    def test_a_single_weight_is_allowed(self) -> None:
        weights = ScoreWeights(exposure=1.0, depth=0.0, openness=0.0)
        assert weights.total == pytest.approx(1.0)

    def test_negative_weights_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            ScoreWeights(depth=-0.5)


class TestPipelineConfig:
    def test_identifiers_are_normalised_once(self) -> None:
        config = PipelineConfig(entry_id=" 8hog ", ligand_code="98i", chain_id=" A ")
        assert (config.entry_id, config.ligand_code, config.chain_id) == (
            "8HOG",
            "98I",
            "A",
        )

    def test_empty_entry_id_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="entry_id"):
            PipelineConfig(entry_id="   ")

    def test_a_template_config_has_no_entry_until_one_is_set(self) -> None:
        template = PipelineConfig()
        assert template.entry_id is None
        with pytest.raises(ValueError, match="no entry_id"):
            template.require_entry_id()
        assert template.with_overrides(entry_id=" 8hog ").require_entry_id() == "8HOG"

    def test_a_template_records_the_missing_entry_as_null(self) -> None:
        assert PipelineConfig().to_dict()["entry_id"] is None

    def test_unknown_assembly_option_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="assembly_chains"):
            PipelineConfig(entry_id="8HOG", assembly_chains="everything")

    def test_with_overrides_revalidates(self) -> None:
        config = PipelineConfig(entry_id="8HOG")
        assert config.with_overrides(ligand_code="98i").ligand_code == "98I"
        with pytest.raises(ValueError):
            config.with_overrides(model_index=-1)

    def test_to_dict_is_json_serialisable(self, tmp_path: Path) -> None:
        # The provenance block is written as JSON, so a Path left in the
        # snapshot would fail the run only at the very end, after the work.
        config = PipelineConfig(
            entry_id="8HOG",
            cache_dir=tmp_path,
            output_dir=tmp_path / "out",
            contacts=ContactParams(cutoff=4.0),
        )
        restored = json.loads(json.dumps(config.to_dict()))
        assert restored["entry_id"] == "8HOG"
        assert restored["cache_dir"] == str(tmp_path)
        assert restored["contacts"]["cutoff"] == pytest.approx(4.0)

    def test_frozen(self) -> None:
        config = PipelineConfig(entry_id="8HOG")
        with pytest.raises(AttributeError):
            config.entry_id = "1ABC"  # type: ignore[misc]
