import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer

DISTRICT_FIX = {
    ("кировский", "Кировский р-н", "Кировскии", "Кировский "): "Кировский",
    ("Ленинский р-н", "ленинский", "Ленинскийй", "Ленинский "): "Ленинский",
    ("советский", "Советский р-н", " Советский", "Cоветский"): "Советский",
    ("первомайский", "Первомайский р-н", "Первомайский ", "Перво-майский"): "Первомайский",
    ("заречный", "Заречный р-н", "Зареченский", "Заречный "): "Заречный",
    ("октябрьский", "Октябрьский р-н", "ОКТЯБРЬСКИЙ", "Октябрьский "): "Октябрьский",
    ("Северный р-н", "северный", "Северный ", "Cеверный"): "Северный",
    ("железнодорожный", "Ж/д", "Железнодорожный р-н", "Ж/Д район"): "Железнодорожный",
    ("центральный", "Центральный р-н", "Центр.", " Центральный"): "Центральный",
    ("лесной", "Лесной р-н", "Лесной мкр.", "Лесной "): "Лесной",
    ("промышленный", "Промышленный р-н", "Пром.", "Промышленный "): "Промышленный",
    ("южный", "Южный р-н", "ЮЖНЫЙ", "Южный "): "Южный",
}


FLAT_DISTRICT_MAP = {
    variant.strip().lower(): clean_name
    for variants_tuple, clean_name in DISTRICT_FIX.items()
    for variant in variants_tuple
}


def enforce_data_types(df):
    df = df.copy()

    num_cols = [
        'total_area', 'living_area', 'kitchen_area', 'year_built',
        'ceiling_height', 'max_tenants', 'metro_distance_m',
        'distance_to_center_km', 'floor', 'floors_total'
    ]

    cat_cols = [
        'district', 'house_type', 'elevator', 'rooms', 'renovation',
        'furniture', 'appliances', 'parking', 'pets_allowed', 'seller_type', 'balcony'
    ]

    for col in num_cols:
        if col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.replace(',', '.', regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce').astype(float)

    for col in cat_cols:
        if col in df.columns:
            mask = df[col].notna()
            clean_series = pd.Series(np.nan, index=df.index, dtype=object)
            clean_series.loc[mask] = (
                df.loc[mask, col]
                .astype(str)
                .str.strip()
                .str.replace(r'\.0$', '', regex=True)
            )
            df[col] = clean_series

    return df



def clean_text(df):
    df = df.copy()
    cat_cols = ['district', 'house_type', 'elevator', 'rooms', 'renovation', 'furniture', 'appliances', 'parking',
                'pets_allowed', 'seller_type']

    for col in cat_cols:
        if col in df.columns:
            mask = df[col].notna()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip().str.lower().str.replace('ё', 'е', regex=False)

    return df


def standardization_of_district_names(df):
    df = clean_text(df)

    if 'district' in df.columns:
        mask = df['district'].notna()
        df.loc[mask, 'district'] = df.loc[mask, 'district'].replace(FLAT_DISTRICT_MAP)
    return df


def ceiling_height_to_m(df):
    df = df.copy()

    if 'ceiling_height' in df.columns:
        df['ceiling_height'] = df['ceiling_height'].astype(float)
        mask_ceil = df['ceiling_height'] > 20
        df.loc[mask_ceil, 'ceiling_height'] = df.loc[mask_ceil, 'ceiling_height'] / 100

    return df


def metro_distance_to_m(df):
    df = df.copy()

    if 'metro_distance_m' in df.columns:
        df['metro_distance_m'] = df['metro_distance_m'].astype(float)
        mask_cm = df['metro_distance_m'] > 10000
        df.loc[mask_cm, 'metro_distance_m'] = df.loc[mask_cm, 'metro_distance_m'] / 100

    return df

def fix_numeric_units(df):
    df = df.copy()

    if 'kitchen_area' in df.columns and 'rooms' in df.columns:
        is_studio = df['rooms'] == 'студия'
        df.loc[is_studio & df['kitchen_area'].isna(), 'kitchen_area'] = 0.0

    df = ceiling_height_to_m(df)
    df = metro_distance_to_m(df)

    return df


def create_new_features(df):
    df = df.copy()
    if 'kitchen_area' in df.columns and 'total_area' in df.columns:
        df['kitchen_ratio'] = np.where(df['total_area'] > 0, df['kitchen_area'] / df['total_area'], np.nan)
    if 'floor' in df.columns and 'floors_total' in df.columns:
        df['is_first_floor'] = (df['floor'] == 1).astype(int)
        df['is_last_floor'] = (df['floor'] == df['floors_total']).astype(int)
    if 'year_built' in df.columns:
        df['building_age'] = 2026 - df['year_built']
    if 'total_area' in df.columns and 'max_tenants' in df.columns:
        df['area_per_tenant'] = np.where(df['max_tenants'] > 0, df['total_area'] / df['max_tenants'], np.nan)
    if 'metro_distance_m' in df.columns:
        df['log_metro_distance'] = np.log1p(df['metro_distance_m'].clip(lower=0))
    if 'distance_to_center_km' in df.columns:
        df['log_center_distance'] = np.log1p(df['distance_to_center_km'].clip(lower=0))
    if 'floor' in df.columns and 'elevator' in df.columns:
        no_elevator = df['elevator'].astype(str).str.strip().str.lower() == 'нет'
        df['high_floor_no_elevator'] = ((df['floor'] > 4) & no_elevator).astype(int)
    return df


def build_pipeline(model):
    num_median_cols = [
        'total_area', 'kitchen_area', 'year_built', 'ceiling_height',
        'max_tenants', 'metro_distance_m', 'distance_to_center_km',
        'floor', 'floors_total', 'kitchen_ratio', 'is_first_floor',
        'is_last_floor', 'building_age', 'area_per_tenant',
        'log_metro_distance', 'log_center_distance', 'high_floor_no_elevator'
    ]
    cat_cols = [
        'district', 'house_type', 'elevator', 'rooms', 'renovation',
        'furniture', 'appliances', 'parking', 'pets_allowed', 'seller_type', 'balcony'
    ]
    num_median_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='не указано')),
                         ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])

    preprocessor = ColumnTransformer(
        transformers=[('num_med', num_median_pipe, num_median_cols), ('cat', cat_pipe, cat_cols)],
        remainder='drop'
    )
    return Pipeline(steps=[
        ('cast_types', FunctionTransformer(enforce_data_types)),
        ('clean_text', FunctionTransformer(standardization_of_district_names)),
        ('fix_units', FunctionTransformer(fix_numeric_units)),
        ('add_features', FunctionTransformer(create_new_features)),
        ('preprocessor', preprocessor),
        ('model', model)
    ])


