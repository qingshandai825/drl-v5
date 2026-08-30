from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments.batch_unaware_baseline_diagnosis import _calibration


def test_formal_batch4_profiles_use_one_moderate_efficiency_gain():
    config = load_config(Path(__file__).parents[1] / "configs/base.yaml")
    frame = _calibration(config)
    assert len(frame) == 4
    assert set(frame.source_type) == {"synthetic_batch_calibration"}
    assert (frame.T_batch4 > frame.T_batch1).all()
    assert (frame.T_batch4 / 4 < frame.T_batch1).all()
    assert frame.efficiency_gain.tolist() == pytest.approx([2.0] * 4)


def test_formal_batch_backend_can_be_enabled_without_missing_profile():
    config = load_config(Path(__file__).parents[1] / "configs/base.yaml")
    config["batch"]["enabled"] = True
    simulator = Simulator(config, [])
    assert simulator.max_batch_size == 4
    assert simulator.base_service_time("resnet", "A100", 4) == pytest.approx(0.036)
    assert simulator.base_service_time("bert", "T4", 4) == pytest.approx(0.120)
