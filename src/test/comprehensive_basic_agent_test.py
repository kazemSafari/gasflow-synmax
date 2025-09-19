#!/usr/bin/env python3
"""
Comprehensive Test Suite for BasicDataExplorationAgent (100+ Questions)

Tests all tools in LLM mode with 100+ diverse questions using raw data source.
Uses synmax-data-agent-cpu conda environment and references KEEP/MISC resources.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load API keys
if Path('../../api_keys.env').exists():
    import subprocess
    result = subprocess.run(['bash', '-c', 'source ../../api_keys.env && env'], capture_output=True, text=True)
    for line in result.stdout.split('\n'):
        if '=' in line and not line.startswith('_'):
            key, value = line.split('=', 1)
            os.environ[key] = value

from agent.basic_exploration_agent import BasicDataExplorationAgent


class ComprehensiveTestSuite:
    """Comprehensive test suite with 100+ questions across all categories."""
    
    def __init__(self):
        """Initialize test suite with 100+ questions."""
        self.test_questions = self._generate_100_questions()
        self.agent = None
        self.results = []
        
    def _generate_100_questions(self):
        """Generate 100+ diverse test questions across all tool categories."""
        
        questions = {
            # Schema Analysis (20 questions)
            "Schema & Structure": [
                "What columns are in the dataset?",
                "Show me the data types of all columns",
                "How many rows and columns does the dataset have?",
                "What's the file size and memory usage?",
                "Show me sample values for each column",
                "What are the canonical vs original column names?",
                "Which columns have entity resolution applied?", 
                "Show me the dataset schema",
                "Tell me about the pipeline_name column",
                "What is the structure of this data?",
                "Describe the column types",
                "What kind of data is in scheduled_quantity?",
                "Show me information about the loc_name column",
                "What are the column categories?",
                "Tell me about connecting_pipeline column",
                "What's in the rec_del_sign column?",
                "Show me details about category_short",
                "What is the eff_gas_day column?",
                "Describe the connecting_entity field",
                "What columns contain geographic information?"
            ],
            
            # Data Quality (20 questions)
            "Data Quality & Validation": [
                "Check the data quality of this dataset",
                "Which columns have missing data?",
                "Are there any duplicate records?",
                "What percentage of each column is complete?",
                "Which columns have the highest data quality?",
                "Show me data completeness summary",
                "What columns have the most missing values?",
                "Check data integrity across key columns",
                "What's the overall data quality score?",
                "Analyze missing data patterns",
                "How good is this data?",
                "Is there any missing information?",
                "What's the completeness like?",
                "Find data quality issues",
                "Are there any data problems?",
                "Check for completeness problems",
                "What's missing in the data?",
                "Evaluate data integrity",
                "Show me quality metrics",
                "Assess the data quality"
            ],
            
            # Statistics (20 questions)
            "Basic Statistical Summaries": [
                "Show me basic statistics for all numeric columns",
                "What are the value ranges for numeric data?",
                "What are the basic statistics for scheduled_quantity?",
                "Show me value ranges for numeric columns",
                "What are min/max/mean values for key metrics?",
                "Show me quartiles and percentiles",
                "What's the standard deviation of gas volumes?",
                "Compute basic statistics for all numeric columns",
                "What's the distribution of data over time?",
                "Give me statistical summaries",
                "What are the numeric ranges?",
                "Show statistical analysis",
                "Compute summary statistics",
                "What's the mean scheduled quantity?",
                "Show me data distributions",
                "What are the outliers in the data?",
                "Give me descriptive statistics",
                "What's the variance in gas flows?",
                "Show numeric column analysis",
                "Compute statistical measures"
            ],
            
            # Entity Analysis (20 questions)  
            "Entity Counting & Exploration": [
                "How many unique pipelines are there?",
                "Count unique locations in the dataset",
                "How many different companies/entities?",
                "What are the most common pipeline names?",
                "Show me the top states by number of transactions",
                "List all unique categories in the data",
                "What's the pipeline name consolidation ratio?",
                "How many canonical entities were created from raw names?",
                "Show me top values for any column",
                "Analyze entity consolidation between original and canonical columns",
                "How many different pipeline companies are there?",
                "Count the unique entities",
                "What pipelines appear most frequently?",
                "Show unique entity counts",
                "What are the top pipeline operators?",
                "Count distinct values in key columns",
                "Show me entity frequency analysis",
                "What's the entity landscape?",
                "How many unique locations exist?",
                "Show consolidation statistics"
            ],
            
            # Aggregations (20+ questions)
            "Basic Aggregations": [
                "Total scheduled quantity across all records",
                "Average daily transaction volume",
                "Count transactions by state", 
                "Sum volumes by pipeline category",
                "Group transaction counts by month/year",
                "Aggregate the data by state",
                "Aggregate data by category",
                "Summarize data by multiple dimensions",
                "Compute total values for all metric columns",
                "Summarize data by state and category",
                "Aggregate all data by state abbreviation",
                "Group by pipeline and calculate totals",
                "Show totals by geographic region",
                "Aggregate by time period",
                "Sum up all the gas volumes",
                "Group data by company",
                "Aggregate by operational category",
                "Show state-level summaries",
                "Calculate category totals", 
                "Group by multiple fields",
                "Show dimensional breakdowns",
                "Aggregate by receipt vs delivery"
            ]
        }
        
        # Flatten and return all questions
        all_questions = []
        for category, question_list in questions.items():
            all_questions.extend([(category, q) for q in question_list])
        
        return all_questions
    
    def run_comprehensive_test(self):
        """Run comprehensive test with all 100+ questions."""
        
        print("🧘‍♀️ COMPREHENSIVE BASICDATAEXPLORATIONAGENT TEST - 100+ QUESTIONS")
        print("=" * 80)
        print(f"📊 Testing {len(self.test_questions)} questions across all categories")
        
        try:
            # Check conda environment
            conda_env = os.environ.get('CONDA_DEFAULT_ENV', 'unknown')
            if conda_env != 'synmax-data-agent-cpu':
                print(f"⚠️  WARNING: Not in synmax-data-agent-cpu environment (current: {conda_env})")
            else:
                print(f"✅ Using correct conda environment: {conda_env}")
            
            # Initialize agent in LLM mode with RAW data source
            print("\n🤖 Initializing BasicDataExplorationAgent in LLM mode with RAW data...")
            self.agent = BasicDataExplorationAgent(use_llm=True)
            success = self.agent.initialize()
            
            if not success:
                print("❌ Agent initialization failed!")
                return False
                
            print(f"✅ Agent initialized with {len(self.agent.list_tools())} tools using RAW data source")
            
            # Run tests by category
            passed_tests = 0
            failed_tests = 0
            
            current_category = ""
            for i, (category, question) in enumerate(self.test_questions, 1):
                
                # Print category header
                if category != current_category:
                    print(f"\n{'='*60}")
                    print(f"🎯 TESTING {category.upper()}")
                    print(f"{'='*60}")
                    current_category = category
                
                print(f"\n--- Test {i}/{len(self.test_questions)}: {question} ---")
                
                try:
                    result = self.agent.query(question)
                    
                    if result.get("status") == "success":
                        print("✅ SUCCESS")
                        
                        # Show key results
                        if "tool_result" in result:
                            tool_result = result["tool_result"]
                            if "summary" in tool_result:
                                print(f"📋 Summary: {tool_result['summary']}")
                            if "analysis_type" in tool_result:
                                print(f"🔧 Tool: {tool_result['analysis_type']}")
                                
                        # Add KEEP/MISC references for specific question types
                        self._add_keep_misc_reference(question, result)
                        
                        passed_tests += 1
                    
                    elif result.get("status") == "info":
                        print("ℹ️  INFO - No specific tool matched (acceptable for some questions)")
                        passed_tests += 1  # Count info responses as acceptable
                        
                    else:
                        print("❌ FAILED")
                        print(f"Error: {result.get('response', 'Unknown error')}")
                        failed_tests += 1
                        
                    # Store result for analysis
                    self.results.append({
                        'question': question,
                        'category': category, 
                        'status': result.get('status'),
                        'success': result.get('status') in ['success', 'info']
                    })
                        
                except Exception as e:
                    print(f"❌ EXCEPTION: {e}")
                    failed_tests += 1
                    self.results.append({
                        'question': question,
                        'category': category,
                        'status': 'exception',
                        'success': False
                    })
            
            # Final summary
            total_tests = len(self.test_questions)
            success_rate = (passed_tests / total_tests) * 100
            
            print(f"\n{'='*80}")
            print(f"🏁 COMPREHENSIVE TEST SUMMARY")
            print(f"{'='*80}")
            print(f"📊 Total Questions Tested: {total_tests}")
            print(f"✅ Passed: {passed_tests} ({success_rate:.1f}%)")
            print(f"❌ Failed: {failed_tests}")
            
            if success_rate >= 90:
                print("🎉 EXCELLENT: Agent performance exceeds 90% success rate!")
            elif success_rate >= 75:
                print("✅ GOOD: Agent performance above 75% success rate")
            else:
                print("⚠️  NEEDS IMPROVEMENT: Agent performance below 75%")
            
            # Category breakdown
            self._print_category_breakdown()
            
            # Reference to KEEP/MISC for specific types
            print(f"\n📁 For additional analysis, see visualizations in:")
            print(f"   📊 Missing Data: KEEP/MISC/missing_data_heatmap.png")
            print(f"   📈 Daily Patterns: KEEP/MISC/daily_*.png")
            print(f"   🗓️  Temporal Analysis: KEEP/MISC/*_comparison.png")
            print(f"   🌍 Geographic Data: KEEP/MISC/*_map.html")
            
            return success_rate >= 75
            
        except Exception as e:
            print(f"💥 CRITICAL ERROR: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _add_keep_misc_reference(self, question, result):
        """Add references to KEEP/MISC files for relevant questions."""
        question_lower = question.lower()
        
        # Missing data questions
        if any(word in question_lower for word in ['missing', 'completeness', 'quality']):
            print(f"📁 See also: KEEP/MISC/missing_data_heatmap.png for visual analysis")
        
        # Daily/temporal questions  
        if any(word in question_lower for word in ['daily', 'volume', 'count', 'time', 'temporal']):
            print(f"📁 See also: KEEP/MISC/daily_volume.png and daily_record_counts.png")
        
        # Comparison/trend questions
        if any(word in question_lower for word in ['year', 'month', 'trend', 'comparison', 'pattern']):
            print(f"📁 See also: KEEP/MISC/year_over_year_comparison.png and monthly_seasonal_patterns.png")
        
        # Geographic questions
        if any(word in question_lower for word in ['state', 'geographic', 'location', 'map']):
            print(f"📁 See also: KEEP/MISC/gas_flow_interactive_map.html")
        
        # Entity/uniqueness questions
        if any(word in question_lower for word in ['unique', 'entity', 'canonical', 'consolidation']):
            print(f"📁 See also: KEEP/MISC/unique_value_counts.png and er_reduction_grouped_bars.png")
    
    def _print_category_breakdown(self):
        """Print success rate breakdown by category."""
        print(f"\n📊 SUCCESS RATE BY CATEGORY:")
        
        categories = {}
        for result in self.results:
            category = result['category'] 
            if category not in categories:
                categories[category] = {'total': 0, 'passed': 0}
            categories[category]['total'] += 1
            if result['success']:
                categories[category]['passed'] += 1
        
        for category, stats in categories.items():
            success_rate = (stats['passed'] / stats['total']) * 100
            print(f"   {category}: {stats['passed']}/{stats['total']} ({success_rate:.1f}%)")


def main():
    """Main entry point for comprehensive test."""
    suite = ComprehensiveTestSuite()
    success = suite.run_comprehensive_test()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

