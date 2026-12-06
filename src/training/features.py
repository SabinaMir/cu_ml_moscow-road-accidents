import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

TARGET = "injury_level"  # строится при сборке данных, см. prep.raw
LEVEL_NAMES = (
    "0: нет ни погибших, ни участников с отметкой о стационаре",
    "1: кто-то лечится в стационаре, погибших нет",
    "2: есть погибшие",
)

# Явный список признаков модели: только то, что известно в момент вызова
CATEGORICAL = ["category", "light", "region_group", "district"]
NUMERIC = ["lat", "lon", "hour", "weekday", "month", "participants_count", "vehicles_count"]
LISTS = ["weather", "road_conditions", "nearby", "participant_categories"]
MODEL_COLUMNS = CATEGORICAL + NUMERIC + LISTS

FEATURE_GROUPS = {
    "время": ("hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend", "is_night"),
    "география": ("distance_to_moscow", "coordinates_missing"),
    "взаимодействия": ("pedestrian_in_dark", "motorcycle_at_night", "stretch_outside_moscow"),
}


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """Копия таблицы с календарными признаками hour, weekday, month, year.

    year нужен для разбиения по времени, в модель он не входит.
    """
    when = frame["datetime"].dt

    return frame.assign(
        hour=when.hour,
        weekday=when.day_of_week,
        month=when.month,
        year=when.year,
    )


def list_items(cell) -> list:
    """Значения одной ячейки со списком. Пустая ячейка (None) дает пустой список."""
    if cell is None:
        return []

    return list(cell)


def add_experiment_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Признаки из времени, координат и условий вызова. Считаются для каждой строки."""
    hour_angle = 2 * np.pi * frame["hour"] / 24
    month_angle = 2 * np.pi * (frame["month"] - 1) / 12
    night = frame["hour"].between(0, 5)

    # расстояние до центра Москвы в км, с приближением на широте Москвы
    north_km = (frame["lat"] - 55.7558) * 111
    east_km = (frame["lon"] - 37.6176) * 63
    dark = frame["light"].str.startswith("В темное время суток", na=False)
    pedestrian = frame["category"].eq("Наезд на пешехода").fillna(False)
    motorcycle = frame["participant_categories"].map(lambda v: "Мотоциклисты" in list_items(v))
    stretch = frame["nearby"].map(lambda v: "Перегон (нет объектов на месте ДТП)" in list_items(v))
    outside_moscow = frame["region_group"].eq("Московская область")

    return frame.assign(
        hour_sin=np.sin(hour_angle), hour_cos=np.cos(hour_angle),
        month_sin=np.sin(month_angle), month_cos=np.cos(month_angle),
        is_weekend=frame["weekday"].ge(5).astype(int), is_night=night.astype(int),
        distance_to_moscow=np.hypot(north_km, east_km),
        coordinates_missing=(frame["lat"].isna() | frame["lon"].isna()).astype(int),
        pedestrian_in_dark=(pedestrian & dark).astype(int),
        motorcycle_at_night=(motorcycle & night).astype(int),
        stretch_outside_moscow=(stretch & outside_moscow).astype(int),
    )


def list_encoder(min_count: int = 50) -> CountVectorizer:
    """Кодировщик одной колонки со списками во флаги 0/1.

    CountVectorizer обычно считает слова в тексте. Здесь 'словами' служат элементы списка,
    поэтому ему передана своя функция разбора list_items.

    - словарь значений строится только в fit, то есть на train;
    - значение попадает в словарь, если оно есть хотя бы в min_count строках;
    - незнакомые значения при transform пропускаются;
    - binary=True дает 0 или 1, даже если значение в списке повторяется.
    """
    return CountVectorizer(analyzer=list_items, binary=True, min_df=min_count, dtype=np.int8)
