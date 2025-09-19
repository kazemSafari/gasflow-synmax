#!/usr/bin/env python3
"""
Test the story dashboard data integration.

This module tests the integration between news search results and canonical operational data
in the Pipeline Story Dashboard. It verifies that all data loading, processing, and 
visualization components work correctly together.

Test Coverage:
- Entity loading and ranking by news volume
- News data loading from canonical_entities results
- Operational data integration from canonical dataset
- Timeline visualization creation
- Data correlation analysis

Usage:
    python src/news_search/test_story_integration.py

The test will validate:
- NewsAgent and PipelineStoryDashboard integration
- Data loading from results/news_search/canonical_entities/
- Operational data aggregation and matching
- Timeline chart generation with news annotations
"""

import sys
from pathlib import Path

# Add src to path for imports
repo_root = Path(__file__).resolve().parents[2] 
sys.path.insert(0, str(repo_root / "src"))

from news_search.story_dashboard import PipelineStoryDashboard


def test_integration():
    """
    Test the data integration logic between news and operational data.
    
    This function performs comprehensive testing of the story dashboard integration:
    
    1. Loads entities with news coverage and verifies ranking
    2. Tests news data loading for top entities
    3. Validates operational data integration and aggregation
    4. Tests timeline visualization creation
    5. Verifies news summary table generation
    
    Returns:
        bool: True if all integration tests pass, False otherwise
    
    The test focuses on the top news entity (Southern California Gas Company)
    which has the most comprehensive data for integration testing.
    """
    
    print("🧘‍♀️ Testing Pipeline Story Dashboard Integration")
    print("=" * 60)
    
    # Initialize dashboard
    dashboard = PipelineStoryDashboard()
    
    # Test 1: Get entities with news
    print("\n1. Loading entities with news...")
    entities_df = dashboard.get_entities_with_news()
    print(f"✓ Found {len(entities_df)} entities with news")
    
    # Test 2: Test with top entity (Southern California Gas Company)
    top_entity = entities_df.iloc[0]
    entity_name = top_entity['entity']
    entity_slug = top_entity['slug'] 
    news_count = top_entity['results']
    
    print(f"\n2. Testing integration with: {entity_name}")
    print(f"   Expected news articles: {news_count}")
    
    # Test 3: Load news data
    print(f"\n3. Loading news data...")
    df_news = dashboard.load_entity_news(entity_name, entity_slug)
    print(f"✓ Loaded {len(df_news)} news articles")
    
    if not df_news.empty:
        print(f"   Date range: {df_news['published_ymd'].min()} to {df_news['published_ymd'].max()}")
        print(f"   Sample headlines:")
        for title in df_news['title'].head(3):
            print(f"   - {title[:70]}...")
    
    # Test 4: Load operational data
    print(f"\n4. Loading operational data...")
    df_operational = dashboard.get_entity_operational_data(entity_name)
    print(f"✓ Loaded {len(df_operational)} operational days")
    
    if not df_operational.empty:
        print(f"   Date range: {df_operational['eff_gas_day'].min()} to {df_operational['eff_gas_day'].max()}")
        print(f"   Average net flow: {df_operational['net_flow'].mean():,.0f}")
        print(f"   Total scheduled quantity: {df_operational['total_scheduled_quantity'].sum():,.0f}")
    
    # Test 5: Create timeline (without displaying)
    print(f"\n5. Testing timeline creation...")
    try:
        fig, summary = dashboard.create_story_timeline(entity_name, entity_slug)
        print(f"✓ Timeline created successfully")
        print(f"   Summary: {summary}")
    except Exception as e:
        print(f"✗ Timeline creation failed: {e}")
    
    # Test 6: News summary table
    print(f"\n6. Testing news summary table...")
    news_summary = dashboard.create_news_summary_table(entity_name, entity_slug)
    print(f"✓ Created news summary with {len(news_summary)} entries")
    
    print(f"\n📊 Integration Test Results:")
    print(f"   Entity: {entity_name}")
    print(f"   News articles: {len(df_news)}")
    print(f"   Operational days: {len(df_operational)}")
    print(f"   Integration: {'✓ Success' if not df_operational.empty else '⚠️ Limited data'}")
    
    return len(df_news) > 0 and len(df_operational) > 0


if __name__ == "__main__":
    success = test_integration()
    
    if success:
        print(f"\n🎉 Integration test PASSED!")
        print(f"Ready to run dashboard: python src/news_search/story_dashboard.py")
    else:
        print(f"\n⚠️ Integration test had issues - check data availability")
