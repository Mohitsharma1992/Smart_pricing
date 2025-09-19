"""
Database Generator Demo

This script demonstrates how to use the DatabaseGenerator
to create SQLite databases from CSV and Excel files.
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.append('.')

def demo_database_generation():
    """Demonstrate database generation from various file types."""

    print("🛠️  Database Generator Demo")
    print("=" * 50)

    try:
        from database_generator import DatabaseGenerator

        # Initialize generator
        generator = DatabaseGenerator()

        print("✅ DatabaseGenerator initialized")

        # Example 1: Generate from CSV (if available)
        csv_example = Path("../data/unsecured_lending_dummy_1000_readable_with_deciles.csv")
        if csv_example.exists():
            print(f"\n📄 Example 1: Processing CSV file")
            print(f"   Input: {csv_example}")

            db_path = generator.generate_from_csv(
                csv_example,
                table_name="unsecured_lending",
                db_name="demo_unsecured_lending.db"
            )

            print(f"   Output: {db_path}")
        else:
            print(f"\n⚠️  CSV example file not found: {csv_example}")

        # Example 2: Generate from Excel (if available)
        excel_example = Path("../data/example.xlsx")  # This might not exist
        if excel_example.exists():
            print(f"\n📊 Example 2: Processing Excel file")
            print(f"   Input: {excel_example}")

            db_path = generator.generate_from_excel(
                excel_example,
                table_name="excel_data",
                db_name="demo_excel.db"
            )

            print(f"   Output: {db_path}")
        else:
            print(f"\nℹ️  Excel example: Create an Excel file at {excel_example} to test")

        # Example 3: Multi-table database
        print(f"\n📦 Example 3: Multi-table database concept")
        print("   To create multi-table DB from multiple files:")
        print("   python database_generator.py file1.csv file2.xlsx --multi-table --db-name combined.db")

        print("\n🎯 Demo completed successfully!")

    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure database_generator.py is in the same directory")

    except Exception as e:
        print(f"❌ Demo error: {e}")


def show_usage_examples():
    """Show command-line usage examples."""

    print("\n📚 Usage Examples")
    print("=" * 30)

    examples = [
        "# Generate database from CSV",
        "python database_generator.py data/customers.csv",
        "",
        "# Generate with custom table and database names",
        "python database_generator.py data/sales.csv -t sales_data -n sales.db",
        "",
        "# Generate from Excel file",
        "python database_generator.py data/inventory.xlsx",
        "",
        "# Create multi-table database from multiple files",
        "python database_generator.py data/*.csv --multi-table --db-name combined.db",
        "",
        "# Specify output directory",
        "python database_generator.py data/input.csv -o databases/",
        "",
        "# Use in Python code",
        "from database_generator import DatabaseGenerator",
        "gen = DatabaseGenerator()",
        "db_path = gen.generate_from_csv('data/input.csv')"
    ]

    for example in examples:
        print(example)


if __name__ == "__main__":
    demo_database_generation()
    show_usage_examples()

    print("\n💡 Tips:")
    print("- The generator automatically detects data types")
    print("- Column names are cleaned to be SQLite-compatible")
    print("- Missing values are handled appropriately")
    print("- Progress is shown during processing")