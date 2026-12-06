import pandas as pd

from analysis.plots import level_shares
from training.features import TARGET


def test_level_shares_accepts_index_repeated_by_explode():
    data = pd.DataFrame({
        "region_group": ["Москва", "Москва", "Москва"],
        "participant_categories": [["Пешеходы", "Пассажиры"], ["Пешеходы"], []],
        TARGET: [0, 2, 1],
    }).explode("participant_categories")

    table = level_shares(data, "participant_categories")

    assert table.loc[("Москва", "Пешеходы")].tolist() == [50, 0, 50, 2]
    assert table.loc[("Москва", "Пассажиры")].tolist() == [100, 0, 0, 1]
