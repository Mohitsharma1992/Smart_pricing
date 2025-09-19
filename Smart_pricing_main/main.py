"""
Main Agentic Flow Orchestrator

This module coordinates the entire agentic pipeline:
1. Data ingestion and database setup
2. OpenAI connection initialization
3. SQL agent creation and query processing
4. End-to-end user query handling
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any

# Import our custom modules
from data_ingestion import DataIngestionAgent
from openai_connector import OpenAIConnector
from sql_agent import SQLAgent


class AgenticDataQuerySystem:
    """Main orchestrator for the agentic data query system."""

    def __init__(self,
                 openai_api_key: Optional[str] = None,
                 db_path: Optional[str] = None):
        """
        Initialize the agentic system.

        Args:
            openai_api_key: OpenAI API key (optional, can use env var)
            db_path: Path to existing SQLite database (optional, uses default if None)
        """
        self.db_path = db_path

        # Initialize components
        self.data_agent = None
        self.openai_connector = None
        self.sql_agent = None

        # Setup components
        self._setup_components(openai_api_key)

    def _setup_components(self, openai_api_key: Optional[str]):
        """Setup all components of the agentic system."""
        try:
            # 1. Setup data ingestion (connects to existing database)
            print("Setting up data ingestion...")
            self.data_agent = DataIngestionAgent(self.db_path)

            # 2. Setup OpenAI connection
            print("Setting up OpenAI connection...")
            self.openai_connector = OpenAIConnector(api_key=openai_api_key)

            # 3. Setup SQL agent
            print("Setting up SQL agent...")
            self._setup_sql_agent()

            print("✅ Agentic system setup complete!")

        except Exception as e:
            print(f"❌ Error setting up agentic system: {e}")
            raise

    def _setup_sql_agent(self):
        """Setup the SQL agent with database connection."""
        try:
            # Get database connection from data agent
            db_connection = self.data_agent.conn
            if not db_connection:
                raise ValueError("No database connection available")

            # Create SQL agent
            self.sql_agent = SQLAgent(self.openai_connector, db_connection)

            # Setup LangChain components
            self.sql_agent.setup_langchain_components()

            print("✅ SQL agent setup complete")

        except Exception as e:
            print(f"❌ Error setting up SQL agent: {e}")
            raise

    def process_query(self, user_query: str) -> Dict[str, Any]:
        """
        Process a user query through the complete agentic pipeline.

        Args:
            user_query: Natural language query from user

        Returns:
            Dictionary with query results and metadata
        """
        try:
            print(f"Processing query: {user_query}")

            # Get schema information
            schema_info = self.data_agent.get_schema_info()

            # Process through SQL agent
            result = self.sql_agent.process_user_query(user_query, schema_info)

            return result

        except Exception as e:
            return {
                "error": str(e),
                "query": user_query,
                "success": False
            }

    def get_system_status(self) -> Dict[str, Any]:
        """Get status of all system components."""
        # TODO: Check status of all components
        pass

    def cleanup(self):
        """Clean up resources."""
        if self.data_agent:
            self.data_agent.close_connection()
        print("🧹 Cleanup complete")


def main():
    """Main entry point for command-line usage."""
    import argparse

    parser = argparse.ArgumentParser(description="Agentic Data Query System")
    parser.add_argument("--api-key", help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--db-path", help="Path to existing SQLite database (optional, uses default if not provided)")

    args = parser.parse_args()

    # Initialize system
    system = AgenticDataQuerySystem(
        openai_api_key=args.api_key,
        db_path=args.db_path
    )

    try:
        # Interactive query loop
        print("\n🤖 Agentic Data Query System Ready!")
        print("Type your questions about the data (or 'quit' to exit)")

        while True:
            user_query = input("\nYour query: ").strip()

            if user_query.lower() in ['quit', 'exit', 'q']:
                break

            if not user_query:
                continue

            # Process query
            result = system.process_query(user_query)

            # Display result
            if result.get("success", False):
                print(f"\n📊 SQL Query: {result.get('sql_query', 'N/A')}")
                print(f"🤖 Answer: {result.get('human_response', 'N/A')}")
            else:
                print(f"❌ Error: {result.get('error', 'Unknown error')}")

    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    finally:
        system.cleanup()


if __name__ == "__main__":
    main()