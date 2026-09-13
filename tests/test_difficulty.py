from vc4k.goct_data import apply_difficulty


def test_apply_difficulty_overrides():
    ddc = {"charts": [{"difficulty_fine": 2.0}]}
    apply_difficulty(ddc, 5.0)
    assert ddc["charts"][0]["difficulty_fine"] == 5.0


def test_apply_difficulty_none_keeps_the_charts_own_value():
    ddc = {"charts": [{"difficulty_fine": 2.0}]}
    apply_difficulty(ddc, None)
    assert ddc["charts"][0]["difficulty_fine"] == 2.0
