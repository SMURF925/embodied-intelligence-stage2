import pytest

from stage2_5.labs.api_warmups import WARMUPS


@pytest.mark.parametrize("day", sorted(WARMUPS))
def test_each_api_warmup_runs(day: int) -> None:
    result = WARMUPS[day]()
    assert isinstance(result, dict)
    assert result
