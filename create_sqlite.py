#!/usr/bin/env python3
"""
SQLite Database Creator for Windows
This script creates SQLite databases from .sql files, equivalent to:
sqlite3 data/sqldb.db
.read data/sql/<filename>.sql
"""

import sqlite3
import os
import sys
import glob

def create_database_from_sql(sql_file_path, db_path):
    """
    Create a SQLite database from a .sql file

    Args:
        sql_file_path (str): Path to the .sql file
        db_path (str): Path where the database should be created
    """
    if not os.path.exists(sql_file_path):
        print(f"Error: SQL file '{sql_file_path}' not found.")
        return False

    try:
        # Connect to SQLite database (creates it if it doesn't exist)
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        print(f"Creating database: {db_path}")
        print(f"Executing SQL from: {sql_file_path}")

        # Read and execute the SQL file
        with open(sql_file_path, 'r', encoding='utf-8') as sql_file:
            sql_content = sql_file.read()

        # Split SQL commands (basic approach - may need refinement for complex files)
        sql_commands = sql_content.split(';')

        for command in sql_commands:
            command = command.strip()
            if command:  # Skip empty commands
                try:
                    cursor.execute(command)
                    print(f"Executed: {command[:50]}...")
                except sqlite3.Error as e:
                    print(f"Error executing command: {e}")
                    print(f"Command was: {command}")

        # Commit changes
        conn.commit()
        print(f"Database created successfully: {db_path}")

        # Test the database with a simple query
        try:
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()
            if tables:
                print(f"Tables created: {[table[0] for table in tables]}")
            else:
                print("Warning: No tables were created. Check your SQL file.")
        except sqlite3.Error as e:
            print(f"Could not list tables: {e}")

        conn.close()
        return True

    except sqlite3.Error as e:
        print(f"SQLite error: {e}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False

def main():
    if len(sys.argv) < 2:
        print("Usage: python create_sqlite.py <sql_file>")
        print("Example: python create_sqlite.py data/sql/example_database.sql")
        print()
        print("This will create 'data/example_database.db' from the SQL file.")
        print()
        print("Available SQL files:")
        sql_files = glob.glob("data/sql/*.sql")
        if sql_files:
            for sql_file in sql_files:
                print(f"  {sql_file}")
        else:
            print("  No .sql files found in data/sql/")
            print("  Copy your .sql files to data/sql/ directory first.")
        return

    sql_file = sys.argv[1]

    # Determine database name from SQL file
    sql_filename = os.path.basename(sql_file)
    db_name = sql_filename.replace('.sql', '.db')
    db_path = f"data/{db_name}"

    print(f"SQL file: {sql_file}")
    print(f"Database: {db_path}")
    print()

    success = create_database_from_sql(sql_file, db_path)
    if success:
        print("\nDatabase creation completed successfully!")
        print(f"You can now query the database: {db_path}")
    else:
        print("\nDatabase creation failed.")

if __name__ == "__main__":
    main()