import pytest

from thesischeck import metrics
from thesischeck.config import CardConfig

from .acme import make_acme


@pytest.fixture
def acme() -> metrics.Inputs:
    return make_acme()


@pytest.fixture
def card_cfg() -> CardConfig:
    return CardConfig(erp=0.05, erp_source="test")
