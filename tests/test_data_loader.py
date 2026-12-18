
import pytest
import os
from unittest.mock import patch, mock_open
from src.pipeline.data_loader import DataLoader
from src.utils.models import Bin

class TestDataLoader:
    @pytest.fixture
    def mock_csv_data(self):
        return (
            "bin_id,latitude,longitude,bin_type,priority\n"
            "1,13.0,80.2,residential,medium\n"
            "2,13.1,80.3,commercial,high\n"
        )

    @pytest.fixture
    def mock_fill_data(self):
        return (
            "bin_id,fill_percentage\n"
            "1,75.0\n"
            "2,90.0\n"
        )

    def test_load_problem_instance(self, tmp_path, mock_csv_data, mock_fill_data):
        # Setup mock files
        bin_file = tmp_path / "bin_locations_chennai.csv"
        fill_file = tmp_path / "bin_fill_history_chennai.csv"
        bin_file.write_text(mock_csv_data)
        fill_file.write_text(mock_fill_data)

        loader = DataLoader(str(tmp_path))
        bins = loader.load_problem_instance()

        assert len(bins) == 2
        assert isinstance(bins[0], Bin)
        assert bins[0].id == 1
        assert bins[0].fill_level == 75.0
        assert bins[1].id == 2
        assert bins[1].fill_level == 90.0

    def test_file_not_found(self):
        loader = DataLoader("/non/existent/path")
        with pytest.raises(FileNotFoundError):
            loader.load_problem_instance()

    def test_default_fill_level(self, tmp_path):
        # Test when fill file is missing, should default to 50.0
        bin_data = "bin_id,latitude,longitude,bin_type,priority\n1,13.0,80.2,residential,medium"
        bin_file = tmp_path / "bin_locations_chennai.csv"
        bin_file.write_text(bin_data)

        loader = DataLoader(str(tmp_path))
        bins = loader.load_problem_instance()
        
        assert len(bins) == 1
        assert bins[0].fill_level == 50.0
