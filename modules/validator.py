import warnings
import pandas as pd

def invalid_input_data(df):
    bad_living = df['living_area'] > df['total_area']
    bad_kitchen = df['kitchen_area'] > df['total_area']

    sum_areas = df['living_area'].fillna(0) + df['kitchen_area'].fillna(0)
    bad_sum_area = (df['total_area'] < sum_areas) & (~bad_living) & (~bad_kitchen)

    bad_floor = df['floor'] > df['floors_total']

    return bad_living, bad_kitchen, bad_sum_area, bad_floor