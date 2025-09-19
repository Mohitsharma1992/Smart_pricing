"""
Example Usage of Agentic Data Query System

This script demonstrates how to use the agentic system
with sample data and queries.
"""

import os
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.append('.')

def demo_agentic_system():
    """Demonstrate the agentic data query system."""

    print("🚀 Agentic Data Query System Demo")
    print("=" * 50)

    # Check if required packages are installed
    try:
        import pandas as pd
        import openai
        from langchain_openai import ChatOpenAI
        print("✅ Required packages are installed")
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("Please install requirements: pip install -r requirements_agentic.txt")
        return

    # Check for OpenAI API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY environment variable not set")
        print("Please set your OpenAI API key:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        return

    print("✅ OpenAI API key found")

    # Check for sample data file
    sample_data_path = "data/unsecured_lending_dummy_1000_readable_with_deciles.csv"
    if not Path(sample_data_path).exists():
        print(f"❌ Sample data file not found: {sample_data_path}")
        print("Please ensure the data file exists")
        return

    print("✅ Sample data file found")

    # Import our modules (this will work once they're implemented)
    try:
        from data_ingestion import DataIngestionAgent
        from openai_connector import OpenAIConnector
        from sql_agent import SQLAgent
        from main import AgenticDataQuerySystem

        print("✅ All modules imported successfully")

        # Example usage (commented out until modules are fully implemented)
        """
        # Initialize system
        system = AgenticDataQuerySystem(
            data_file_path=sample_data_path,
            openai_api_key=api_key
        )

        # Example queries
        queries = [
            "What is the average payment amount?",
            "How many customers have a credit limit above 5000?",
            "What is the total spending by customers with high model decile scores?"
        ]

        for query in queries:
            print(f"\n🔍 Query: {query}")
            result = system.process_query(query)

            if result.get("success"):
                print(f"📊 SQL: {result.get('sql_query', 'N/A')}")
                print(f"🤖 Answer: {result.get('human_response', 'N/A')}")
            else:
                print(f"❌ Error: {result.get('error', 'Unknown error')}")

        # Cleanup
        system.cleanup()
        """

        print("\n📝 Note: Uncomment the example code above once all modules are fully implemented")

    except ImportError as e:
        print(f"❌ Error importing modules: {e}")
        print("Please ensure all modules are properly implemented")

    print("\n🎯 Demo setup check complete!")


def test_individual_components():
    """Test individual components separately."""

    print("\n🧪 Testing Individual Components")
    print("=" * 40)

    # Test OpenAI Connector
    try:
        from openai_connector import OpenAIConnector

        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            connector = OpenAIConnector(api_key=api_key)
            print("✅ OpenAI Connector initialized successfully")

            # Test simple text generation
            test_prompt = "Say 'Hello, World!' in a friendly way."
            response = connector.generate_text(test_prompt, max_tokens=50)
            print(f"✅ OpenAI test response: {response[:100]}...")
        else:
            print("⚠️  OpenAI API key not available for testing")

    except Exception as e:
        print(f"❌ OpenAI Connector test failed: {e}")

    # Test Data Ingestion (basic)
    try:
        from data_ingestion import DataIngestionAgent
        print("✅ Data Ingestion module imported successfully")
    except Exception as e:
        print(f"❌ Data Ingestion import failed: {e}")


if __name__ == "__main__":
    demo_agentic_system()
    test_individual_components()

    print("\n📚 Next Steps:")
    print("1. Implement the TODO sections in each module")
    print("2. Test with sample data")
    print("3. Add error handling and logging")
    print("4. Create unit tests")
    print("5. Add configuration management")