#!/usr/bin/env python3
"""
Trend Metrics Module
Statistical trend calculation utilities for natural gas pipeline data

Provides comprehensive statistical methods including:
- Moving averages (simple, exponential, weighted)
- Seasonal decomposition (additive, multiplicative, STL)
- Volatility metrics (rolling std, GARCH, coefficient of variation)
- Growth analysis (YoY, MoM, CAGR, rolling growth)
- Change point detection
- Smoothing techniques
"""

import pandas as pd
import numpy as np
from scipy import stats, signal
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from statsmodels.tsa.seasonal import seasonal_decompose, STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import adfuller, kpss
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

import ruptures as rpt


class TrendMetrics:
    """Comprehensive statistical trend analysis utilities."""
    
    def __init__(self, config: Dict):
        """Initialize with configuration parameters."""
        self.config = config
        self.scaler = StandardScaler()
    
    def calculate_moving_averages(self, series: pd.Series, windows: List[int] = None) -> pd.DataFrame:
        """Calculate various types of moving averages."""
        if windows is None:
            windows = self.config.get('statistical_methods', {}).get('moving_averages', {}).get('windows', [7, 30, 90])
        
        result = pd.DataFrame(index=series.index)
        result['original'] = series
        
        # Simple Moving Averages
        for window in windows:
            result[f'sma_{window}'] = series.rolling(window=window, center=True).mean()
        
        # Exponential Moving Averages
        for window in windows:
            alpha = 2.0 / (window + 1)
            result[f'ema_{window}'] = series.ewm(alpha=alpha).mean()
        
        # Weighted Moving Averages
        for window in windows:
            weights = np.arange(1, window + 1)
            result[f'wma_{window}'] = series.rolling(window=window).apply(
                lambda x: np.average(x, weights=weights[:len(x)]) if len(x) == window else np.nan
            )
        
        return result
    
    def seasonal_decomposition(self, series: pd.Series, method: str = 'additive', 
                             period: int = 365) -> Dict[str, pd.Series]:
        """Perform seasonal decomposition using multiple methods."""
        results = {}
        
        # Clean series for decomposition
        clean_series = series.dropna()
        if len(clean_series) < 2 * period:
            print(f"Warning: Series too short for seasonal decomposition (need >= {2*period}, have {len(clean_series)})")
            return results
        
        try:
            # Classical decomposition
            if method in ['additive', 'multiplicative']:
                decomp = seasonal_decompose(clean_series, model=method, period=period, extrapolate_trend='freq')
                results['classical'] = {
                    'trend': decomp.trend,
                    'seasonal': decomp.seasonal,
                    'residual': decomp.resid,
                    'observed': decomp.observed
                }
            
            # STL Decomposition
            try:
                stl = STL(clean_series, seasonal=period)
                stl_result = stl.fit()
                results['stl'] = {
                    'trend': stl_result.trend,
                    'seasonal': stl_result.seasonal,
                    'residual': stl_result.resid,
                    'observed': clean_series
                }
            except Exception as e:
                print(f"STL decomposition failed: {e}")
                
        except Exception as e:
            print(f"Seasonal decomposition failed: {e}")
        
        return results
    
    def calculate_volatility_metrics(self, series: pd.Series, windows: List[int] = None) -> pd.DataFrame:
        """Calculate comprehensive volatility metrics."""
        if windows is None:
            windows = self.config.get('trend_analysis', {}).get('volatility_analysis', {}).get('rolling_windows', [7, 30, 90])
        
        result = pd.DataFrame(index=series.index)
        result['value'] = series
        
        for window in windows:
            # Rolling standard deviation
            result[f'rolling_std_{window}'] = series.rolling(window=window).std()
            
            # Rolling variance
            result[f'rolling_var_{window}'] = series.rolling(window=window).var()
            
            # Coefficient of variation
            rolling_mean = series.rolling(window=window).mean()
            rolling_std = series.rolling(window=window).std()
            result[f'coeff_var_{window}'] = rolling_std / (rolling_mean + 1e-6)
            
            # Interquartile range
            result[f'iqr_{window}'] = series.rolling(window=window).apply(
                lambda x: np.percentile(x, 75) - np.percentile(x, 25)
            )
            
            # Mean absolute deviation
            result[f'mad_{window}'] = series.rolling(window=window).apply(
                lambda x: np.mean(np.abs(x - np.mean(x)))
            )
        
        return result
    
    def calculate_growth_metrics(self, series: pd.Series) -> pd.DataFrame:
        """Calculate various growth metrics."""
        result = pd.DataFrame(index=series.index)
        result['value'] = series
        
        # Period-over-period growth
        result['daily_growth'] = series.pct_change()
        result['weekly_growth'] = series.pct_change(periods=7)
        result['monthly_growth'] = series.pct_change(periods=30)
        result['quarterly_growth'] = series.pct_change(periods=90)
        result['yearly_growth'] = series.pct_change(periods=365)
        
        # Rolling growth rates
        for window in [30, 90, 365]:
            result[f'rolling_growth_{window}'] = series.rolling(window=window).apply(
                lambda x: (x.iloc[-1] / x.iloc[0] - 1) if len(x) > 1 and x.iloc[0] != 0 else np.nan
            )
        
        # Cumulative Annual Growth Rate (CAGR)
        def calculate_cagr(values, periods):
            if len(values) < 2 or values.iloc[0] <= 0:
                return np.nan
            return ((values.iloc[-1] / values.iloc[0]) ** (365.25 / periods) - 1)
        
        for window in [90, 180, 365, 730]:  # 3m, 6m, 1y, 2y windows
            result[f'cagr_{window}'] = series.rolling(window=window).apply(
                lambda x: calculate_cagr(x, len(x))
            )
        
        return result
    
    def detect_trend_strength(self, series: pd.Series) -> Dict[str, float]:
        """Detect trend strength using multiple methods."""
        results = {}
        
        # Linear trend strength
        x = np.arange(len(series))
        y = series.dropna().values
        if len(y) > 1:
            slope, intercept, r_value, p_value, std_err = stats.linregress(x[:len(y)], y)
            results['linear_trend'] = {
                'slope': slope,
                'r_squared': r_value**2,
                'p_value': p_value,
                'significance': 'significant' if p_value < 0.05 else 'not_significant'
            }
        
        # Mann-Kendall trend test
        try:
            from scipy.stats import kendalltau
            tau, p_val = kendalltau(x[:len(y)], y)
            results['mann_kendall'] = {
                'tau': tau,
                'p_value': p_val,
                'trend': 'increasing' if tau > 0 and p_val < 0.05 else 'decreasing' if tau < 0 and p_val < 0.05 else 'no_trend'
            }
        except Exception:
            pass
        
        # Stationarity tests
        try:
            # Augmented Dickey-Fuller test
            adf_stat, adf_p_value, _, _, adf_critical, _ = adfuller(y)
            results['stationarity'] = {
                'adf_statistic': adf_stat,
                'adf_p_value': adf_p_value,
                'is_stationary': adf_p_value < 0.05
            }
        except Exception:
            pass
        
        return results
    
    def detect_change_points(self, series: pd.Series, method: str = 'pelt', 
                           min_size: int = 30) -> List[int]:
        """Detect change points in the time series."""
        try:
            clean_series = series.dropna().values
            if len(clean_series) < min_size * 2:
                return []
            
            # Initialize change point detection
            if method == 'pelt':
                algo = rpt.Pelt(model="rbf").fit(clean_series)
            elif method == 'dynp':
                algo = rpt.Dynp(model="l2").fit(clean_series)
            else:  # ruptures
                algo = rpt.BottomUp(model="l2").fit(clean_series)
            
            # Find change points
            change_points = algo.predict(pen=10)
            
            # Convert back to original index
            valid_indices = series.dropna().index
            change_point_dates = [valid_indices[cp-1] for cp in change_points[:-1] if cp-1 < len(valid_indices)]
            
            return change_point_dates
            
        except Exception as e:
            print(f"Change point detection failed: {e}")
            return []
    
    def calculate_fourier_components(self, series: pd.Series, 
                                   n_components: int = 5) -> pd.DataFrame:
        """Extract Fourier components for frequency analysis."""
        clean_series = series.dropna()
        
        # Perform FFT
        fft_values = np.fft.fft(clean_series.values)
        fft_freq = np.fft.fftfreq(len(clean_series))
        
        # Get dominant frequencies
        power_spectrum = np.abs(fft_values)**2
        dominant_indices = np.argsort(power_spectrum)[-n_components-1:-1][::-1]
        
        result = pd.DataFrame(index=clean_series.index)
        result['original'] = clean_series
        
        # Reconstruct signal components
        for i, idx in enumerate(dominant_indices):
            if idx > 0:  # Skip DC component
                freq = fft_freq[idx]
                period = 1 / abs(freq) if freq != 0 else np.inf
                amplitude = 2 * np.abs(fft_values[idx]) / len(clean_series)
                phase = np.angle(fft_values[idx])
                
                # Create sinusoidal component
                t = np.arange(len(clean_series))
                component = amplitude * np.cos(2 * np.pi * freq * t + phase)
                result[f'fourier_component_{i+1}'] = component
                
        return result
    
    def calculate_autocorrelation(self, series: pd.Series, 
                                max_lags: int = 50) -> pd.DataFrame:
        """Calculate autocorrelation function."""
        clean_series = series.dropna()
        
        autocorr_values = []
        lags = range(max_lags + 1)
        
        for lag in lags:
            if lag == 0:
                autocorr_values.append(1.0)
            else:
                corr = clean_series.autocorr(lag=lag)
                autocorr_values.append(corr if not pd.isna(corr) else 0.0)
        
        result = pd.DataFrame({
            'lag': lags,
            'autocorrelation': autocorr_values
        })
        
        return result
    
    def smooth_series(self, series: pd.Series, method: str = 'savgol', 
                     **kwargs) -> pd.Series:
        """Apply various smoothing techniques."""
        clean_series = series.dropna()
        
        if method == 'savgol':
            window_length = kwargs.get('window_length', 31)
            polyorder = kwargs.get('polyorder', 3)
            if len(clean_series) >= window_length:
                smoothed = pd.Series(
                    signal.savgol_filter(clean_series.values, window_length, polyorder),
                    index=clean_series.index
                )
            else:
                smoothed = clean_series
                
        elif method == 'lowess':
            from statsmodels.nonparametric.smoothers_lowess import lowess
            frac = kwargs.get('frac', 0.1)
            smoothed_values = lowess(clean_series.values, np.arange(len(clean_series)), frac=frac)[:, 1]
            smoothed = pd.Series(smoothed_values, index=clean_series.index)
            
        elif method == 'exponential':
            alpha = kwargs.get('alpha', 0.1)
            smoothed = clean_series.ewm(alpha=alpha).mean()
            
        else:
            smoothed = clean_series
        
        # Align with original series
        result = series.copy()
        result.loc[clean_series.index] = smoothed
        
        return result
    
    def calculate_trend_summary(self, series: pd.Series) -> Dict:
        """Calculate comprehensive trend summary statistics."""
        clean_series = series.dropna()
        
        if len(clean_series) == 0:
            return {}
        
        summary = {
            'basic_stats': {
                'count': len(clean_series),
                'mean': clean_series.mean(),
                'std': clean_series.std(),
                'min': clean_series.min(),
                'max': clean_series.max(),
                'median': clean_series.median(),
                'skewness': clean_series.skew(),
                'kurtosis': clean_series.kurtosis()
            },
            'trend_metrics': self.detect_trend_strength(clean_series),
            'volatility': {
                'coefficient_of_variation': clean_series.std() / clean_series.mean() if clean_series.mean() != 0 else np.nan,
                'range_normalized': (clean_series.max() - clean_series.min()) / clean_series.mean() if clean_series.mean() != 0 else np.nan
            },
            'temporal_stats': {
                'start_date': clean_series.index.min(),
                'end_date': clean_series.index.max(),
                'duration_days': (clean_series.index.max() - clean_series.index.min()).days,
                'data_frequency': pd.infer_freq(clean_series.index)
            }
        }
        
        # Change points
        change_points = self.detect_change_points(clean_series)
        summary['change_points'] = {
            'count': len(change_points),
            'dates': change_points
        }
        
        return summary
