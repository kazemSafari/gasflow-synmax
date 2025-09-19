#!/usr/bin/env python3
"""
Pipeline Profiler Module
Individual pipeline deep-dive analysis for natural gas pipeline data

Provides detailed profiling and characterization including:
- Individual pipeline trend profiles
- Operational pattern analysis
- Capacity utilization assessment
- Seasonal behavior characterization
- Performance benchmarking
- Anomaly detection and outlier analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

from .trend_metrics import TrendMetrics


class PipelineProfiler:
    """Deep-dive analysis for individual natural gas pipelines."""
    
    def __init__(self, config: Dict):
        """Initialize with configuration parameters."""
        self.config = config
        self.trend_metrics = TrendMetrics(config)
    
    def create_pipeline_profile(self, pipeline_name: str, 
                              pipeline_data: Dict[str, pd.DataFrame]) -> Dict:
        """Create comprehensive profile for a single pipeline."""
        profile = {
            'pipeline_name': pipeline_name,
            'metadata': {},
            'operational_characteristics': {},
            'trend_analysis': {},
            'seasonal_patterns': {},
            'capacity_analysis': {},
            'performance_metrics': {},
            'anomaly_detection': {}
        }
        
        # Extract daily data for detailed analysis
        daily_data = pipeline_data.get('daily', {}).get('raw_data')
        if daily_data is None or len(daily_data) == 0:
            return profile
        
        # Basic metadata
        profile['metadata'] = self._extract_metadata(daily_data)
        
        # Operational characteristics
        profile['operational_characteristics'] = self._analyze_operational_patterns(daily_data)
        
        # Comprehensive trend analysis
        profile['trend_analysis'] = self._analyze_comprehensive_trends(pipeline_data)
        
        # Seasonal behavior
        profile['seasonal_patterns'] = self._analyze_seasonal_behavior(daily_data)
        
        # Capacity utilization
        profile['capacity_analysis'] = self._analyze_capacity_utilization(daily_data)
        
        # Performance metrics
        profile['performance_metrics'] = self._calculate_performance_metrics(daily_data)
        
        # Anomaly detection
        profile['anomaly_detection'] = self._detect_operational_anomalies(daily_data)
        
        return profile
    
    def _extract_metadata(self, daily_data: pd.DataFrame) -> Dict:
        """Extract basic metadata about the pipeline's operations."""
        netflow_series = daily_data['netflow']
        
        return {
            'data_range': {
                'start_date': daily_data.index.min().isoformat(),
                'end_date': daily_data.index.max().isoformat(),
                'total_days': len(daily_data),
                'active_days': netflow_series.notna().sum(),
                'coverage_ratio': netflow_series.notna().sum() / len(daily_data)
            },
            'volume_summary': {
                'total_netflow': netflow_series.sum(),
                'total_absolute_flow': daily_data['absolute_flow'].sum(),
                'total_transactions': daily_data['transaction_count'].sum(),
                'avg_daily_netflow': netflow_series.mean(),
                'avg_daily_absolute_flow': daily_data['absolute_flow'].mean(),
                'avg_daily_transactions': daily_data['transaction_count'].mean()
            },
            'data_quality': {
                'missing_days': netflow_series.isna().sum(),
                'zero_flow_days': (netflow_series == 0).sum(),
                'negative_flow_days': (netflow_series < 0).sum(),
                'positive_flow_days': (netflow_series > 0).sum()
            }
        }
    
    def _analyze_operational_patterns(self, daily_data: pd.DataFrame) -> Dict:
        """Analyze operational patterns and behaviors."""
        netflow_series = daily_data['netflow']
        
        # Day-of-week patterns
        daily_data_with_dow = daily_data.copy()
        daily_data_with_dow['day_of_week'] = daily_data_with_dow.index.dayofweek
        daily_data_with_dow['day_name'] = daily_data_with_dow.index.day_name()
        
        dow_patterns = daily_data_with_dow.groupby('day_name').agg({
            'netflow': ['mean', 'std', 'count'],
            'absolute_flow': 'mean',
            'transaction_count': 'mean'
        }).round(2)
        
        # Month patterns
        daily_data_with_month = daily_data.copy()
        daily_data_with_month['month'] = daily_data_with_month.index.month
        daily_data_with_month['month_name'] = daily_data_with_month.index.month_name()
        
        month_patterns = daily_data_with_month.groupby('month_name').agg({
            'netflow': ['mean', 'std', 'count'],
            'absolute_flow': 'mean',
            'transaction_count': 'mean'
        }).round(2)
        
        # Flow direction analysis
        flow_direction = {
            'predominant_direction': 'receipt' if netflow_series.mean() > 0 else 'delivery',
            'direction_consistency': abs(netflow_series.mean()) / netflow_series.std() if netflow_series.std() > 0 else 0,
            'direction_changes': (netflow_series.diff().abs() > netflow_series.std()).sum(),
            'bidirectional_days': ((netflow_series > 0).sum(), (netflow_series < 0).sum(), (netflow_series == 0).sum())
        }
        
        return {
            'day_of_week_patterns': dow_patterns.to_dict(),
            'monthly_patterns': month_patterns.to_dict(),
            'flow_direction_analysis': flow_direction,
            'operational_stability': {
                'coefficient_of_variation': netflow_series.std() / abs(netflow_series.mean()) if netflow_series.mean() != 0 else np.inf,
                'flow_volatility': netflow_series.std(),
                'operational_range': netflow_series.max() - netflow_series.min()
            }
        }
    
    def _analyze_comprehensive_trends(self, pipeline_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze trends across all temporal granularities."""
        trend_results = {}
        
        for granularity, granularity_data in pipeline_data.items():
            if 'raw_data' not in granularity_data:
                continue
            
            data = granularity_data['raw_data']
            netflow_series = data['netflow']
            
            # Trend strength analysis
            trend_strength = self.trend_metrics.detect_trend_strength(netflow_series)
            
            # Growth analysis
            growth_metrics = self.trend_metrics.calculate_growth_metrics(netflow_series)
            
            # Moving average convergence/divergence
            ma_data = self.trend_metrics.calculate_moving_averages(netflow_series)
            
            # Trend persistence
            persistence_metrics = self._calculate_trend_persistence(netflow_series)
            
            trend_results[granularity] = {
                'trend_strength': trend_strength,
                'growth_analysis': self._summarize_growth_metrics(growth_metrics),
                'trend_persistence': persistence_metrics,
                'moving_average_signals': self._analyze_ma_signals(ma_data)
            }
        
        return trend_results
    
    def _analyze_seasonal_behavior(self, daily_data: pd.DataFrame) -> Dict:
        """Analyze seasonal patterns and cyclical behavior."""
        netflow_series = daily_data['netflow']
        
        # Seasonal decomposition
        seasonal_results = self.trend_metrics.seasonal_decomposition(netflow_series)
        
        # Fourier analysis for frequency components
        fourier_components = self.trend_metrics.calculate_fourier_components(netflow_series)
        
        # Autocorrelation analysis
        autocorr = self.trend_metrics.calculate_autocorrelation(netflow_series)
        
        # Seasonal strength metrics
        seasonal_strength = self._calculate_seasonal_strength(seasonal_results)
        
        # Peak season identification
        peak_seasons = self._identify_peak_seasons(daily_data)
        
        return {
            'seasonal_decomposition': seasonal_results,
            'fourier_analysis': fourier_components.describe().to_dict() if not fourier_components.empty else {},
            'autocorrelation': autocorr.to_dict() if not autocorr.empty else {},
            'seasonal_strength': seasonal_strength,
            'peak_seasons': peak_seasons
        }
    
    def _analyze_capacity_utilization(self, daily_data: pd.DataFrame) -> Dict:
        """Analyze pipeline capacity utilization patterns."""
        netflow_series = daily_data['netflow']
        absolute_flow_series = daily_data['absolute_flow']
        
        # Estimate capacity using historical maximum
        estimated_capacity = absolute_flow_series.quantile(0.98)  # 98th percentile as capacity proxy
        
        # Utilization metrics
        utilization_rate = absolute_flow_series / estimated_capacity
        
        capacity_analysis = {
            'capacity_estimates': {
                'historical_max': absolute_flow_series.max(),
                'p95_capacity': absolute_flow_series.quantile(0.95),
                'p98_capacity': estimated_capacity,
                'avg_utilization': utilization_rate.mean(),
                'max_utilization': utilization_rate.max()
            },
            'utilization_patterns': {
                'high_utilization_days': (utilization_rate > 0.8).sum(),
                'medium_utilization_days': ((utilization_rate > 0.5) & (utilization_rate <= 0.8)).sum(),
                'low_utilization_days': (utilization_rate <= 0.5).sum(),
                'zero_flow_days': (utilization_rate == 0).sum()
            },
            'capacity_trends': {
                'utilization_trend': self.trend_metrics.detect_trend_strength(utilization_rate)
            }
        }
        
        return capacity_analysis
    
    def _calculate_performance_metrics(self, daily_data: pd.DataFrame) -> Dict:
        """Calculate operational performance metrics."""
        netflow_series = daily_data['netflow']
        absolute_flow_series = daily_data['absolute_flow']
        transaction_series = daily_data['transaction_count']
        
        performance_metrics = {
            'reliability': {
                'uptime_percentage': (netflow_series.notna() & (netflow_series != 0)).sum() / len(netflow_series),
                'consistency_score': 1 - (netflow_series.std() / abs(netflow_series.mean())) if netflow_series.mean() != 0 else 0,
                'availability_ratio': netflow_series.notna().sum() / len(netflow_series)
            },
            'efficiency': {
                'avg_flow_per_transaction': absolute_flow_series.sum() / transaction_series.sum() if transaction_series.sum() > 0 else 0,
                'flow_transaction_ratio': absolute_flow_series.mean() / transaction_series.mean() if transaction_series.mean() > 0 else 0,
                'throughput_efficiency': absolute_flow_series.mean() / absolute_flow_series.max() if absolute_flow_series.max() > 0 else 0
            },
            'stability': {
                'flow_variance': netflow_series.var(),
                'flow_stability_index': 1 / (1 + netflow_series.std()),
                'regime_changes': self._count_regime_changes(netflow_series)
            }
        }
        
        return performance_metrics
    
    def _detect_operational_anomalies(self, daily_data: pd.DataFrame) -> Dict:
        """Detect operational anomalies and unusual patterns."""
        netflow_series = daily_data['netflow']
        
        # Statistical outlier detection
        q1, q3 = netflow_series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        outliers = netflow_series[(netflow_series < lower_bound) | (netflow_series > upper_bound)]
        
        # Z-score based anomalies
        z_scores = np.abs((netflow_series - netflow_series.mean()) / netflow_series.std())
        z_score_anomalies = netflow_series[z_scores > 3]
        
        # Change point detection
        change_points = self.trend_metrics.detect_change_points(netflow_series)
        
        # Consecutive zero flow periods
        zero_flow_periods = self._identify_zero_flow_periods(netflow_series)
        
        # Extreme flow reversals
        flow_reversals = self._identify_flow_reversals(netflow_series)
        
        return {
            'statistical_outliers': {
                'count': len(outliers),
                'dates': outliers.index.tolist(),
                'values': outliers.tolist(),
                'iqr_bounds': [lower_bound, upper_bound]
            },
            'z_score_anomalies': {
                'count': len(z_score_anomalies),
                'dates': z_score_anomalies.index.tolist(),
                'values': z_score_anomalies.tolist()
            },
            'change_points': {
                'count': len(change_points),
                'dates': change_points
            },
            'operational_issues': {
                'zero_flow_periods': zero_flow_periods,
                'extreme_reversals': flow_reversals
            }
        }
    
    def _calculate_trend_persistence(self, series: pd.Series) -> Dict:
        """Calculate trend persistence metrics."""
        # Hurst exponent estimation
        def hurst_exponent(ts):
            """Calculate Hurst exponent using R/S analysis."""
            lags = range(2, min(100, len(ts)//2))
            tau = [np.std(np.cumsum(ts[:lag] - np.mean(ts[:lag]))) for lag in lags]
            reg = np.polyfit(np.log(lags), np.log(tau), 1)
            return reg[0]
        
        clean_series = series.dropna()
        if len(clean_series) < 20:
            return {}
        
        try:
            hurst = hurst_exponent(clean_series.values)
        except:
            hurst = np.nan
        
        # Trend persistence via autocorrelation
        autocorr_1 = clean_series.autocorr(lag=1) if len(clean_series) > 1 else np.nan
        autocorr_7 = clean_series.autocorr(lag=7) if len(clean_series) > 7 else np.nan
        autocorr_30 = clean_series.autocorr(lag=30) if len(clean_series) > 30 else np.nan
        
        return {
            'hurst_exponent': hurst,
            'persistence_interpretation': self._interpret_hurst(hurst),
            'autocorrelations': {
                'lag_1': autocorr_1,
                'lag_7': autocorr_7,
                'lag_30': autocorr_30
            }
        }
    
    def _summarize_growth_metrics(self, growth_df: pd.DataFrame) -> Dict:
        """Summarize growth analysis results."""
        if growth_df.empty:
            return {}
        
        return {
            'average_daily_growth': growth_df['daily_growth'].mean(),
            'average_weekly_growth': growth_df['weekly_growth'].mean(),
            'average_monthly_growth': growth_df['monthly_growth'].mean(),
            'average_yearly_growth': growth_df['yearly_growth'].mean(),
            'growth_volatility': growth_df['daily_growth'].std(),
            'growth_trend': 'increasing' if growth_df['daily_growth'].mean() > 0 else 'decreasing'
        }
    
    def _analyze_ma_signals(self, ma_df: pd.DataFrame) -> Dict:
        """Analyze moving average signals."""
        if ma_df.empty:
            return {}
        
        signals = {}
        
        # Look for golden cross and death cross patterns
        if 'sma_30' in ma_df.columns and 'sma_90' in ma_df.columns:
            sma_30 = ma_df['sma_30']
            sma_90 = ma_df['sma_90']
            
            # Golden cross: short MA crosses above long MA
            golden_crosses = ((sma_30 > sma_90) & (sma_30.shift(1) <= sma_90.shift(1))).sum()
            death_crosses = ((sma_30 < sma_90) & (sma_30.shift(1) >= sma_90.shift(1))).sum()
            
            signals['ma_crossovers'] = {
                'golden_crosses': golden_crosses,
                'death_crosses': death_crosses,
                'current_signal': 'bullish' if sma_30.iloc[-1] > sma_90.iloc[-1] else 'bearish'
            }
        
        return signals
    
    def _calculate_seasonal_strength(self, seasonal_results: Dict) -> Dict:
        """Calculate seasonal strength metrics."""
        if not seasonal_results or 'classical' not in seasonal_results:
            return {}
        
        classical = seasonal_results['classical']
        if 'seasonal' not in classical or 'residual' not in classical:
            return {}
        
        seasonal_component = classical['seasonal']
        residual_component = classical['residual']
        
        # Seasonal strength as ratio of seasonal variance to residual variance
        seasonal_var = seasonal_component.var()
        residual_var = residual_component.var()
        
        seasonal_strength = seasonal_var / (seasonal_var + residual_var) if (seasonal_var + residual_var) > 0 else 0
        
        return {
            'seasonal_strength': seasonal_strength,
            'interpretation': self._interpret_seasonal_strength(seasonal_strength),
            'seasonal_amplitude': seasonal_component.max() - seasonal_component.min()
        }
    
    def _identify_peak_seasons(self, daily_data: pd.DataFrame) -> Dict:
        """Identify peak seasonal periods."""
        daily_with_month = daily_data.copy()
        daily_with_month['month'] = daily_with_month.index.month
        
        monthly_avg = daily_with_month.groupby('month')['absolute_flow'].mean()
        peak_month = monthly_avg.idxmax()
        low_month = monthly_avg.idxmin()
        
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        return {
            'peak_month': month_names[peak_month - 1],
            'low_month': month_names[low_month - 1],
            'peak_to_low_ratio': monthly_avg.max() / monthly_avg.min() if monthly_avg.min() > 0 else np.inf,
            'monthly_averages': {month_names[i-1]: val for i, val in monthly_avg.items()}
        }
    
    def _count_regime_changes(self, series: pd.Series) -> int:
        """Count significant regime changes in the time series."""
        # Simple regime change detection based on significant mean shifts
        window_size = min(30, len(series) // 10)
        if window_size < 5:
            return 0
        
        rolling_mean = series.rolling(window=window_size).mean()
        mean_changes = rolling_mean.diff().abs()
        threshold = mean_changes.std() * 2
        
        regime_changes = (mean_changes > threshold).sum()
        return regime_changes
    
    def _identify_zero_flow_periods(self, series: pd.Series) -> List[Dict]:
        """Identify periods of consecutive zero flow."""
        zero_mask = (series == 0)
        zero_periods = []
        
        start_date = None
        for date, is_zero in zero_mask.items():
            if is_zero and start_date is None:
                start_date = date
            elif not is_zero and start_date is not None:
                period_length = (date - start_date).days
                if period_length > 1:  # Only report multi-day periods
                    zero_periods.append({
                        'start': start_date.isoformat(),
                        'end': date.isoformat(),
                        'duration_days': period_length
                    })
                start_date = None
        
        return zero_periods
    
    def _identify_flow_reversals(self, series: pd.Series) -> List[Dict]:
        """Identify extreme flow reversals."""
        daily_change = series.diff()
        std_change = daily_change.std()
        extreme_threshold = std_change * 5  # 5 standard deviations
        
        extreme_changes = daily_change[daily_change.abs() > extreme_threshold]
        
        reversals = []
        for date, change in extreme_changes.items():
            reversals.append({
                'date': date.isoformat(),
                'change': change,
                'magnitude': abs(change),
                'direction': 'positive' if change > 0 else 'negative'
            })
        
        return reversals
    
    def _interpret_hurst(self, hurst: float) -> str:
        """Interpret Hurst exponent value."""
        if np.isnan(hurst):
            return 'indeterminate'
        elif hurst < 0.5:
            return 'mean_reverting'
        elif hurst > 0.5:
            return 'persistent_trending'
        else:
            return 'random_walk'
    
    def _interpret_seasonal_strength(self, strength: float) -> str:
        """Interpret seasonal strength value."""
        if strength > 0.7:
            return 'highly_seasonal'
        elif strength > 0.3:
            return 'moderately_seasonal'
        else:
            return 'weakly_seasonal'
