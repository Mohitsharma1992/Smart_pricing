"""
Data Ingestion Module

This module handles:
1. Connecting to existing SQLite database
2. Extracting schema information from the database
3. Providing database connection and table information
4. Supporting queries on the existing database
"""

import pandas as pd
import sqlite3
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import os


class DataIngestionAgent:
    """Agent responsible for connecting to existing database and providing schema information."""

    def __init__(self, db_path: str = None):
        """
        Initialize DataIngestionAgent with existing database.

        Args:
            db_path: Path to existing SQLite database. If None, uses data/example_database.db
        """
        if db_path is None:
            # Default to the existing database in the data folder
            current_dir = Path(__file__).parent.parent
            db_path = current_dir / "data" / "example_database.db"

        self.db_path = str(db_path)
        self.conn = None
        self.schema_info = None
        self.table_names = []

        # Connect to the existing database
        self._connect_to_database()

    def _connect_to_database(self):
        """Connect to the existing SQLite database."""
        try:
            if not Path(self.db_path).exists():
                raise FileNotFoundError(f"Database file not found: {self.db_path}")

            self.conn = sqlite3.connect(self.db_path)
            print(f"✅ Connected to database: {self.db_path}")

            # Get table information
            self._extract_schema_info()

        except Exception as e:
            print(f"❌ Error connecting to database: {e}")
            raise

    def _extract_schema_info(self):
        """Extract schema information from the existing database."""
        try:
            # Get all table names
            cursor = self.conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            self.table_names = [row[0] for row in cursor.fetchall()]

            print(f"📋 Found tables: {self.table_names}")

            # Generate detailed schema information
            schema_parts = []

            for table_name in self.table_names:
                # Get table schema
                cursor.execute(f"PRAGMA table_info({table_name});")
                columns = cursor.fetchall()

                # Get sample data
                cursor.execute(f"SELECT * FROM {table_name} LIMIT 3;")
                sample_data = cursor.fetchall()

                # Format schema information
                table_schema = f"Table: {table_name}\n"
                table_schema += "Columns:\n"

                for col in columns:
                    col_id, col_name, col_type, not_null, default_val, is_pk = col
                    nullable = "NOT NULL" if not_null else "NULL"
                    pk = "PRIMARY KEY" if is_pk else ""
                    table_schema += f"  - {col_name}: {col_type} {nullable} {pk}\n"

                table_schema += f"Sample rows: {len(sample_data)}\n"
                if sample_data:
                    # Get column names for sample
                    col_names = [col[1] for col in columns]
                    sample_df = pd.DataFrame(sample_data, columns=col_names)
                    table_schema += f"Sample data:\n{sample_df.to_string(index=False)}\n"

                schema_parts.append(table_schema)

            self.schema_info = "\n".join(schema_parts)
            print("✅ Schema information extracted successfully")

        except Exception as e:
            print(f"❌ Error extracting schema: {e}")
            self.schema_info = f"Error extracting schema: {e}"

    def get_schema_info(self) -> str:
        """Get database schema information for the agent."""
        return self.schema_info or "No schema information available"

    def get_table_names(self) -> List[str]:
        """Get list of table names in the database."""
        return self.table_names

    def execute_query(self, query: str) -> pd.DataFrame:
        """
        Execute a SQL query on the database.

        Args:
            query: SQL query to execute

        Returns:
            Query results as pandas DataFrame
        """
        try:
            return pd.read_sql_query(query, self.conn)
        except Exception as e:
            print(f"❌ Error executing query: {e}")
            return pd.DataFrame({"error": [str(e)]})

    def get_table_info(self, table_name: str) -> Dict[str, Any]:
        """
        Get detailed information about a specific table.

        Args:
            table_name: Name of the table

        Returns:
            Dictionary with table information
        """
        try:
            cursor = self.conn.cursor()

            # Get column information
            cursor.execute(f"PRAGMA table_info({table_name});")
            columns = cursor.fetchall()

            # Get row count
            cursor.execute(f"SELECT COUNT(*) FROM {table_name};")
            row_count = cursor.fetchone()[0]

            # Get sample data
            cursor.execute(f"SELECT * FROM {table_name} LIMIT 5;")
            sample_data = cursor.fetchall()

            return {
                "table_name": table_name,
                "row_count": row_count,
                "columns": [
                    {
                        "name": col[1],
                        "type": col[2],
                        "not_null": bool(col[3]),
                        "primary_key": bool(col[5])
                    } for col in columns
                ],
                "sample_data": sample_data
            }

        except Exception as e:
            return {"error": str(e)}

    def close_connection(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None
            print("🔌 Database connection closed")

    def __del__(self):
        """Destructor to ensure connection is closed."""
        self.close_connection()


def create_data_ingestion_agent(db_path: str = None) -> DataIngestionAgent:
    """
    Factory function to create a DataIngestionAgent.

    Args:
        db_path: Path to database file. If None, uses default path.

    Returns:
        Configured DataIngestionAgent instance
    """
    return DataIngestionAgent(db_path)


# Example usage
if __name__ == "__main__":
    # Create agent with default database
    agent = create_data_ingestion_agent()

    # Print schema information
    print("\n" + "="*50)
    print("DATABASE SCHEMA INFORMATION")
    print("="*50)
    print(agent.get_schema_info())

    # Show table information
    print("\n" + "="*30)
    print("TABLES FOUND")
    print("="*30)
    for table in agent.get_table_names():
        info = agent.get_table_info(table)
        print(f"\n📊 Table: {table}")
        print(f"   Rows: {info.get('row_count', 'Unknown')}")
        print(f"   Columns: {len(info.get('columns', []))}")

    # Example query
    if agent.get_table_names():
        table_name = agent.get_table_names()[0]
        print(f"\n🔍 Example query on table '{table_name}':")
        result = agent.execute_query(f"SELECT * FROM {table_name} LIMIT 3;")
        print(result)

    # Close connection
    agent.close_connection()