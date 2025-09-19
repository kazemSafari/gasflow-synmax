from __future__ import annotations

from pathlib import Path
import seaborn as sns
from loguru import logger

from src.utils.data_prep import TemporalDataPrep
from src.utils.viz_trends import (
    yearly_trends_log,
    seasonal_patterns_log,
    monthly_trends_log,
    daily_overview_log,
    time_series_decomposition_log,
)
from src.utils.anomalies import (
    windowed_anomaly_plot,
    diagnostic_june_2023,
    rolling_window_only,
)
from src.clustering import (
    pca_plot_improved,
    company_labeled_radar_chart,
    pipeline_groups_log,
    clustering_summary,
)
from src.utils.paths import get_canonical_data_file


class WindowedTemporalAnalyzer:
    def __init__(self, rolling_window: int = 30, pipeline_window_factor: int = 2, output_suffix: str = "windowed"):
        logger.info("WindowedTemporalAnalyzer | input=canonical_dataset | purpose=initialize temporal analyzer with rolling_window={}", rolling_window)
        self.rolling_window = rolling_window
        self.pipeline_window_factor = pipeline_window_factor
        self.output_dir = Path(f"results/temporal_analysis/{output_suffix}_{rolling_window}day")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_palette("husl")
        # Use canonical dataset from data_transformed
        canonical_data_path = get_canonical_data_file()
        self.prep = TemporalDataPrep(canonical_data_path, rolling_window)
        logger.info("WindowedTemporalAnalyzer | output=analyzer_instance | output_dir={}", self.output_dir)

    def load_and_prepare_data(self) -> "WindowedTemporalAnalyzer":
        self.prep.load_and_prepare_data()
        return self

    def create_daily_aggregations(self) -> "WindowedTemporalAnalyzer":
        self.prep.create_daily_aggregations()
        return self

    # Convenience properties for downstream scripts
    @property
    def df(self):
        return self.prep.df

    @property
    def daily_agg(self):
        return self.prep.daily_agg

    def create_pipeline_profiles(self):
        return self.prep.create_pipeline_profiles()

    # Delegations to split modules
    def create_yearly_trends_log(self):
        yearly_trends_log(self.prep.daily_agg, self.prep.df, self.output_dir)

    def create_seasonal_patterns_log(self):
        seasonal_patterns_log(self.prep.df, self.output_dir)

    def create_monthly_trends_log(self):
        monthly_trends_log(self.prep.df, self.output_dir)

    def create_daily_overview_log(self):
        daily_overview_log(self.prep.daily_agg, self.output_dir)

    def create_time_series_decomposition_log(self):
        time_series_decomposition_log(self.prep.daily_agg, self.output_dir)

    def create_windowed_anomaly_detection(self):
        return windowed_anomaly_plot(self.prep.daily_agg, self.rolling_window, self.output_dir)

    def create_diagnostic_june_2023(self):
        diagnostic_june_2023(self.prep.daily_agg, self.rolling_window, self.output_dir)

    def create_rolling_window_only(self):
        rolling_window_only(self.prep.daily_agg, self.rolling_window, self.output_dir)

    def create_pca_plot_improved(self):
        pipeline_daily = self.create_pipeline_profiles()
        labels = pca_plot_improved(self.prep.pipeline_profiles, self.output_dir)
        return labels, pipeline_daily

    def create_company_labeled_radar_chart(self, labels):
        company_labeled_radar_chart(self.prep.pipeline_profiles, labels, self.output_dir)

    def create_pipeline_groups_log(self, pipeline_daily):
        pipeline_groups_log(pipeline_daily, self.prep.pipeline_profiles, self.output_dir)

    def create_pipeline_clustering_log(self, labels):
        clustering_summary(self.prep.pipeline_profiles, labels, self.output_dir)


def run_complete_temporal_analysis(rolling_window: int = 30) -> WindowedTemporalAnalyzer:
    """Run complete windowed temporal analysis pipeline.
    
    Args:
        rolling_window: Rolling window size in days for analysis
        
    Returns:
        WindowedTemporalAnalyzer: Configured analyzer with completed analysis
    """
    logger.info("Complete temporal analysis | input=canonical_dataset | purpose=run full temporal analysis pipeline")
    
    # Initialize analyzer
    analyzer = WindowedTemporalAnalyzer(rolling_window=rolling_window)
    
    # Load and prepare data
    analyzer.load_and_prepare_data()
    analyzer.create_daily_aggregations()
    
    # Run temporal analysis steps
    analyzer.create_yearly_trends_log()
    analyzer.create_seasonal_patterns_log()
    analyzer.create_monthly_trends_log()
    analyzer.create_daily_overview_log()
    analyzer.create_time_series_decomposition_log()
    
    # Run anomaly detection
    analyzer.create_windowed_anomaly_detection()
    analyzer.create_diagnostic_june_2023()
    analyzer.create_rolling_window_only()
    
    # Run clustering analysis
    labels, pipeline_daily = analyzer.create_pca_plot_improved()
    analyzer.create_company_labeled_radar_chart(labels)
    analyzer.create_pipeline_groups_log(pipeline_daily)
    analyzer.create_pipeline_clustering_log(labels)
    
    logger.info("Complete temporal analysis | output=analyzer_with_results | rolling_window={} | output_dir={}", rolling_window, analyzer.output_dir)
    return analyzer


def main() -> None:
    """Main execution function for temporal analysis."""
    logger.info("Starting main temporal analysis execution")
    
    try:
        analyzer = run_complete_temporal_analysis(rolling_window=30)
        print("🎉 SUCCESS! Complete temporal analysis completed.")
        print(f"📁 Results saved to: {analyzer.output_dir}")
        
    except Exception as e:
        logger.error("Temporal analysis failed: {}", e)
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
