from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


class TemporalDataPrep:
    def __init__(self, data_file: Path, rolling_window: int):
        self.data_file = data_file
        self.rolling_window = rolling_window
        self.df: pd.DataFrame | None = None
        self.daily_agg: pd.DataFrame | None = None
        self.pipeline_profiles: pd.DataFrame | None = None

    def load_and_prepare_data(self) -> "TemporalDataPrep":
        # Prefer canonical dataset if available
        from pathlib import Path as _P
        canonical = _P("results/preprocessing/canonical_dataset.parquet")
        data_path = canonical if canonical.exists() else self.data_file
        df = pd.read_parquet(data_path)
        excluded_cols = ['latitude', 'longitude', 'country_name']
        df = df[[c for c in df.columns if c not in excluded_cols]].copy()
        df['eff_gas_day'] = pd.to_datetime(df['eff_gas_day'])
        df = df[df['eff_gas_day'] < '2025-08-01']
        df = df.dropna(subset=['eff_gas_day', 'scheduled_quantity'])
        df['signed_quantity'] = df['scheduled_quantity'] * df['rec_del_sign']
        df['abs_quantity'] = df['scheduled_quantity'].abs()
        signed_clipped = np.clip(df['signed_quantity'], -1e10, 1e10)
        abs_clipped = np.clip(df['abs_quantity'], 0, 1e10)
        df['log_signed_quantity'] = np.sign(signed_clipped) * np.log(1 + np.abs(signed_clipped))
        df['log_abs_quantity'] = np.sign(abs_clipped) * np.log(1 + abs_clipped)
        df['year'] = df['eff_gas_day'].dt.year
        df['month'] = df['eff_gas_day'].dt.month
        df['season'] = df['month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Fall', 10: 'Fall', 11: 'Fall'
        })
        self.df = df
        return self

    def create_daily_aggregations(self) -> "TemporalDataPrep":
        assert self.df is not None, "Call load_and_prepare_data() first"
        df = self.df
        daily = df.groupby('eff_gas_day').agg({
            'signed_quantity': ['sum', 'mean', 'std', 'count'],
            'abs_quantity': ['sum', 'mean'],
            'log_signed_quantity': ['mean', 'std'],
            'log_abs_quantity': ['mean'],
            'pipeline_name': 'nunique'
        }).round(2)
        daily.columns = [
            'signed_total', 'signed_mean', 'signed_std', 'transaction_count',
            'unsigned_total', 'unsigned_mean',
            'log_signed_mean', 'log_signed_std',
            'log_unsigned_mean', 'unique_pipelines'
        ]
        daily = daily.reset_index()
        signed_clipped = np.clip(daily['signed_total'], -1e10, 1e10)
        unsigned_clipped = np.clip(daily['unsigned_total'], 0, 1e10)
        daily['log_signed_total'] = np.sign(signed_clipped) * np.log(1 + np.abs(signed_clipped))
        daily['log_unsigned_total'] = np.sign(unsigned_clipped) * np.log(1 + unsigned_clipped)
        w = self.rolling_window
        daily[f'rolling_{w}_mean'] = daily['signed_total'].rolling(window=w, center=True).mean()
        daily[f'rolling_{w}_std'] = daily['signed_total'].rolling(window=w, center=True).std()
        daily[f'z_score_{w}'] = (daily['signed_total'] - daily[f'rolling_{w}_mean']) / (daily[f'rolling_{w}_std'] + 1e-6)
        daily[f'log_rolling_{w}_mean'] = daily['log_signed_total'].rolling(window=w, center=True).mean()
        daily[f'log_rolling_{w}_std'] = daily['log_signed_total'].rolling(window=w, center=True).std()
        self.daily_agg = daily
        return self

    def create_pipeline_profiles(self) -> pd.DataFrame:
        assert self.df is not None, "Call load_and_prepare_data() first"
        pipeline_daily = self.df.groupby(['pipeline_name', 'eff_gas_day']).agg({
            'signed_quantity': 'sum',
            'abs_quantity': 'sum',
            'log_signed_quantity': 'sum',
            'log_abs_quantity': 'sum'
        }).reset_index()
        pipeline_stats = pipeline_daily.groupby('pipeline_name').agg({
            'signed_quantity': ['mean', 'std', 'sum'],
            'abs_quantity': ['mean', 'sum'],
            'log_signed_quantity': ['mean', 'std', 'sum'],
            'log_abs_quantity': ['mean', 'sum']
        }).round(2)
        pipeline_stats.columns = [
            'signed_mean', 'signed_std', 'signed_total',
            'unsigned_mean', 'unsigned_total',
            'log_signed_mean', 'log_signed_std', 'log_signed_total',
            'log_unsigned_mean', 'log_unsigned_total'
        ]
        self.pipeline_profiles = pipeline_stats.reset_index()
        return pipeline_daily
