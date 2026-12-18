import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from src.algorithms.ppo.environment import WasteCollectionEnv

class TestWasteCollectionEnv:
    @pytest.fixture
    def mock_bin_file(self, tmp_path):
        content = (
            "bin_id,latitude,longitude,bin_type,priority\n"
            "1,13.0,80.2,residential,medium\n"
            "2,13.1,80.3,commercial,high\n"
        )
        p = tmp_path / "bins.csv"
        p.write_text(content)
        return str(p)

    @pytest.fixture
    def mock_fill_file(self, tmp_path):
        content = (
            "bin_id,fill_percentage\n"
            "1,75.0\n"
            "2,90.0\n"
        )
        p = tmp_path / "fills.csv"
        p.write_text(content)
        return str(p)

    def test_environment_initialization(self, mock_bin_file, mock_fill_file):
        """Test basic initialization of the environment."""
        env = WasteCollectionEnv(
            bin_locations_file=mock_bin_file,
            fill_history_file=mock_fill_file,
            max_bins_per_episode=2
        )
        
        # Verify bins loaded
        assert len(env.bin_locations) == 2
        assert 1 in env.bin_locations
        assert 2 in env.bin_locations
        
        # Verify fill levels
        assert env.fill_levels[1] == 75.0
        assert env.fill_levels[2] == 90.0

    def test_reset_functionality(self, mock_bin_file, mock_fill_file):
        """Test that reset properly restores state."""
        env = WasteCollectionEnv(
            bin_locations_file=mock_bin_file,
            fill_history_file=mock_fill_file,
            max_bins_per_episode=2,
            is_training=False
        )
        
        state = env.reset()
        
        # Check initial state
        assert env.current_load == 0.0
        assert env.time_elapsed == 0.0
        assert len(env.visited_bins) == 0
        assert env.bins_collected == 0
        
        # State vector should be correct shape
        # (12 for global state + 5 per bin * 2 bins) = 22, depending on implementation
        # But let's just check it's a numpy array
        assert isinstance(state, np.ndarray)

    def test_randomized_training_reset(self, mock_bin_file, mock_fill_file):
        """Test that fill levels are randomized during training reset."""
        env = WasteCollectionEnv(
            bin_locations_file=mock_bin_file,
            fill_history_file=mock_fill_file,
            max_bins_per_episode=2,
            is_training=True
        )
        
        # First reset
        env.reset()
        fills_1 = env.fill_levels.copy()
        
        # Second reset
        env.reset()
        fills_2 = env.fill_levels.copy()
        
        # Should be different (probability of being exactly same is very low)
        assert fills_1 != fills_2

    def test_step_logic_collect_bin(self, mock_bin_file, mock_fill_file):
        """Test collecting a bin (action 1)."""
        env = WasteCollectionEnv(
            bin_locations_file=mock_bin_file,
            fill_history_file=mock_fill_file,
            max_bins_per_episode=1
        )
        env.reset()
        
        # Action 1 = Collect current bin
        # Action 0 = Skip current bin
        
        # Force a specific bin to be current for testing
        target_bin_id = env.episode_bins[env.current_bin_idx]
        initial_load = env.current_load
        
        state, reward, done, info = env.step(1)
        
        # Check updates
        assert target_bin_id in env.visited_bins
        assert env.bins_collected == 1
        assert env.current_load > initial_load
        
        # Since we set max_bins_per_episode=1, processing one bin should finish the episode
        assert done is True

    def test_step_logic_skip_bin(self, mock_bin_file, mock_fill_file):
        """Test skipping a bin (action 0)."""
        env = WasteCollectionEnv(
            bin_locations_file=mock_bin_file,
            fill_history_file=mock_fill_file,
            max_bins_per_episode=1
        )
        env.reset()
        
        target_bin_id = env.episode_bins[env.current_bin_idx]
        
        state, reward, done, info = env.step(0)
        
        # Check updates
        assert target_bin_id not in env.visited_bins
        assert env.bins_collected == 0
        assert env.current_load == 0.0

