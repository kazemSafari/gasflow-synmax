#!/bin/bash
"""
Demo script for running the Trend Analysis Agent

This script demonstrates both stub (keyword-based) and LLM-powered query processing
for trend analysis dashboard launching.
"""

echo "🚀 Pipeline Trend Analysis Agent Demo"
echo "====================================="

cd "$(dirname "$0")/.."

echo ""
echo "1️⃣ Testing Stub Mode (Keyword-based query processing):"
echo "-------------------------------------------------------"
conda activate synmax-data-agent-cpu && python src/agent/trend_agent.py 2>/dev/null

echo ""
echo "2️⃣ Testing LLM Mode (requires OpenAI API key in api_keys.env):"
echo "----------------------------------------------------------------"
export USE_LLM=true
conda activate synmax-data-agent-cpu && python src/agent/trend_agent.py 2>/dev/null || echo "❌ LLM mode failed (expected if no API key configured)"

echo ""
echo "✅ Demo completed!"
echo ""
echo "🎯 To use the TrendAgent in your code:"
echo "from src.agent.trend_agent import TrendAgent"
echo ""
echo "# Keyword-based processing"
echo "agent = TrendAgent(use_llm=False)"
echo "agent.initialize()"
echo "result = agent.query('Launch the trend dashboard')"
echo ""
echo "# LLM-powered processing (requires API key)"
echo "agent = TrendAgent(use_llm=True)" 
echo "agent.initialize()"
echo "result = agent.query('Show me pipeline trend analysis')"
echo ""
echo "📊 Dashboard will be available at: http://localhost:8050"
