import pytest

from config.model import load_model, read_config


@pytest.fixture
def model():
    return load_model(read_config())
