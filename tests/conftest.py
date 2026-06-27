"""Shared test fixtures."""

import pytest
import tempfile
from pathlib import Path


@pytest.fixture
def temp_db():
    """In-memory SQLite database path for Knowledge Forest tests."""
    return ":memory:"


@pytest.fixture
def temp_dir():
    """Temporary directory that cleans up after test."""
    with tempfile.TemporaryDirectory(prefix="fractalmd_test_") as d:
        yield Path(d)


@pytest.fixture
def alanine_config():
    """System config dict for alanine dipeptide (short test run)."""
    return {
        "name": "alanine_dipeptide_test",
        "pdb_path": "data/systems/alanine_dipeptide/topology.pdb",
        "forcefield_files": ["amber14-all.xml", "amber14/tip3pfb.xml"],
        "water_model": "tip3p",
        "padding_nm": 1.0,
        "ionic_strength_molar": 0.15,
        "temperature_k": 300,
        "pressure_bar": 1.0,
        "timestep_fs": 2.0,
        "minimize_steps": 100,
        "nvt_steps": 100,
        "npt_steps": 100,
        "produce_steps": 100,
        "save_interval_steps": 100,
    }
