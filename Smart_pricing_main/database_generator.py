"""
Database Generator from CSV/Excel Files

This utility program creates SQLite databases from CSV or Excel files,
making them ready for ingestion by the agentic data query system.

Features:
- Support for CSV and Excel files
- Automatic data type detection and conversion
- Data cleaning and preprocessing
- SQLite database creation with proper schema
- Progress tracking and error handling
"""

import pandas as pd
import sqlite3
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import numpy as np
import re
import warnings
from datetime import datetime


class DatabaseGenerator:
    """Generator for creating SQLite databases from CSV/Excel files."""

    def __init__(self, output_dir: str = "data"):
        """
        Initialize DatabaseGenerator.

        Args:
            output_dir: Directory to save generated databases
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def generate_from_csv(self,
                         csv_path: Union[str, Path],
                         table_name: Optional[str] = None,
                         db_name: Optional[str] = None,
                         **kwargs) -> str:
        """
        Generate SQLite database from CSV file.

        Args:
            csv_path: Path to CSV file
            table_name: Name for the table (defaults to filename)
            db_name: Name for database file (defaults to table_name + .db)
            **kwargs: Additional pandas read_csv parameters

        Returns:
            Path to created database file
        """
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        print(f"📄 Processing CSV file: {csv_path}")

        # Read CSV with automatic type detection
        df = self._read_csv_smart(csv_path, **kwargs)

        # Generate table name if not provided
        if table_name is None:
            table_name = self._generate_table_name(csv_path.stem)

        # Generate database name if not provided
        if db_name is None:
            db_name = f"{table_name}.db"

        # Create database
        db_path = self.output_dir / db_name
        return self._create_database(df, table_name, str(db_path))

    def generate_from_excel(self,
                           excel_path: Union[str, Path],
                           sheet_name: Union[str, int] = 0,
                           table_name: Optional[str] = None,
                           db_name: Optional[str] = None,
                           **kwargs) -> str:
        """
        Generate SQLite database from Excel file.

        Args:
            excel_path: Path to Excel file
            sheet_name: Name or index of sheet to read
            table_name: Name for the table (defaults to sheet name)
            db_name: Name for database file (defaults to table_name + .db)
            **kwargs: Additional pandas read_excel parameters

        Returns:
            Path to created database file
        """
        excel_path = Path(excel_path)
        if not excel_path.exists():
            raise FileNotFoundError(f"Excel file not found: {excel_path}")

        print(f"📊 Processing Excel file: {excel_path}")

        # Read Excel with automatic type detection
        df = self._read_excel_smart(excel_path, sheet_name, **kwargs)

        # Generate table name if not provided
        if table_name is None:
            if isinstance(sheet_name, str):
                table_name = self._generate_table_name(sheet_name)
            else:
                table_name = self._generate_table_name(excel_path.stem)

        # Generate database name if not provided
        if db_name is None:
            db_name = f"{table_name}.db"

        # Create database
        db_path = self.output_dir / db_name
        return self._create_database(df, table_name, str(db_path))

    def generate_from_multiple_files(self,
                                   file_paths: List[Union[str, Path]],
                                   db_name: str = "multi_table.db") -> str:
        """
        Generate SQLite database from multiple CSV/Excel files.
        Each file becomes a separate table.

        Args:
            file_paths: List of file paths
            db_name: Name for the database file

        Returns:
            Path to created database file
        """
        db_path = self.output_dir / db_name
        conn = sqlite3.connect(str(db_path))

        try:
            for file_path in file_paths:
                file_path = Path(file_path)

                if file_path.suffix.lower() == '.csv':
                    df = self._read_csv_smart(file_path)
                    table_name = self._generate_table_name(file_path.stem)

                elif file_path.suffix.lower() in ['.xlsx', '.xls']:
                    df = self._read_excel_smart(file_path, 0)
                    table_name = self._generate_table_name(file_path.stem)

                else:
                    print(f"⚠️  Skipping unsupported file type: {file_path}")
                    continue

                # Clean and prepare data
                df = self._clean_dataframe(df)

                # Create table
                df.to_sql(table_name, conn, if_exists='replace', index=False)
                print(f"✅ Created table '{table_name}' with {len(df)} rows")

            print(f"📦 Multi-table database created: {db_path}")
            return str(db_path)

        finally:
            conn.close()

    def _read_csv_smart(self, csv_path: Path, **kwargs) -> pd.DataFrame:
        """Read CSV with smart type detection and error handling."""
        try:
            # First, try to read a sample to detect data types
            sample_df = pd.read_csv(csv_path, nrows=1000, **kwargs)

            # Detect column types
            dtype_dict = self._infer_column_types(sample_df)

            # Read full file with inferred types
            df = pd.read_csv(csv_path, dtype=dtype_dict, **kwargs)

            print(f"📊 CSV loaded: {len(df)} rows, {len(df.columns)} columns")
            return df

        except Exception as e:
            print(f"⚠️  Error reading CSV with type inference: {e}")
            # Fallback to basic reading
            return pd.read_csv(csv_path, **kwargs)

    def _read_excel_smart(self, excel_path: Path, sheet_name: Union[str, int], **kwargs) -> pd.DataFrame:
        """Read Excel with smart type detection and error handling."""
        try:
            # First, try to read a sample to detect data types
            sample_df = pd.read_excel(excel_path, sheet_name=sheet_name, nrows=1000, **kwargs)

            # Detect column types
            dtype_dict = self._infer_column_types(sample_df)

            # Read full file with inferred types
            df = pd.read_excel(excel_path, sheet_name=sheet_name, dtype=dtype_dict, **kwargs)

            print(f"📊 Excel loaded: {len(df)} rows, {len(df.columns)} columns")
            return df

        except Exception as e:
            print(f"⚠️  Error reading Excel with type inference: {e}")
            # Fallback to basic reading
            return pd.read_excel(excel_path, sheet_name=sheet_name, **kwargs)

    def _infer_column_types(self, df: pd.DataFrame) -> Dict[str, str]:
        """Infer appropriate SQLite column types from DataFrame."""
        dtype_mapping = {}

        for col in df.columns:
            # Skip if column has mixed types or is empty
            if df[col].dtype == 'object':
                # Check if it's actually a date
                if self._is_date_column(df[col]):
                    dtype_mapping[col] = 'datetime64[ns]'
                # Check if it's boolean
                elif self._is_boolean_column(df[col]):
                    dtype_mapping[col] = 'bool'
                # Check if it's numeric
                elif self._is_numeric_column(df[col]):
                    # Determine if int or float
                    sample_values = df[col].dropna().head(10)
                    if all(isinstance(x, (int, np.integer)) for x in sample_values):
                        dtype_mapping[col] = 'Int64'  # Nullable integer
                    else:
                        dtype_mapping[col] = 'Float64'  # Nullable float
                else:
                    # Keep as string
                    dtype_mapping[col] = 'string'

            elif df[col].dtype in ['int64', 'int32']:
                dtype_mapping[col] = 'Int64'  # Nullable integer

            elif df[col].dtype in ['float64', 'float32']:
                dtype_mapping[col] = 'Float64'  # Nullable float

            elif df[col].dtype == 'bool':
                dtype_mapping[col] = 'bool'

        return dtype_mapping

    def _is_date_column(self, series: pd.Series) -> bool:
        """Check if a column contains dates."""
        if series.empty:
            return False

        sample = series.dropna().head(5)
        if len(sample) == 0:
            return False

        # Try to parse as dates
        try:
            pd.to_datetime(sample, errors='coerce')
            return True
        except:
            return False

    def _is_boolean_column(self, series: pd.Series) -> bool:
        """Check if a column contains boolean values."""
        if series.empty:
            return False

        sample = series.dropna().head(10)
        if len(sample) == 0:
            return False

        # Check for boolean-like values
        bool_values = {'true', 'false', '1', '0', 'yes', 'no', 'y', 'n'}
        sample_str = sample.astype(str).str.lower()

        return sample_str.isin(bool_values).all()

    def _is_numeric_column(self, series: pd.Series) -> bool:
        """Check if a column contains numeric values."""
        if series.empty:
            return False

        sample = series.dropna().head(10)
        if len(sample) == 0:
            return False

        # Try to convert to numeric
        try:
            pd.to_numeric(sample, errors='coerce')
            return True
        except:
            return False

    def _clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and prepare DataFrame for database insertion."""
        # Remove completely empty rows
        df = df.dropna(how='all')

        # Clean column names
        df.columns = [self._clean_column_name(col) for col in df.columns]

        # Handle NaN values
        df = df.replace({np.nan: None})

        return df

    def _clean_column_name(self, name: str) -> str:
        """Clean column names to be SQLite-compatible."""
        # Remove special characters and replace with underscores
        name = re.sub(r'[^\w]', '_', str(name))

        # Remove multiple underscores
        name = re.sub(r'_+', '_', name)

        # Remove leading/trailing underscores
        name = name.strip('_')

        # Ensure it's not empty
        if not name:
            name = 'column'

        # Ensure it doesn't start with a number
        if name[0].isdigit():
            name = 'col_' + name

        # Truncate if too long (SQLite limit is 255 chars)
        if len(name) > 255:
            name = name[:255]

        return name

    def _generate_table_name(self, base_name: str) -> str:
        """Generate a valid SQLite table name."""
        # Clean the name
        table_name = self._clean_column_name(base_name)

        # Ensure it's lowercase
        table_name = table_name.lower()

        # Remove common file extensions
        table_name = re.sub(r'_csv$|_xlsx$|_xls$', '', table_name)

        return table_name

    def _create_database(self, df: pd.DataFrame, table_name: str, db_path: str) -> str:
        """Create SQLite database from DataFrame."""
        # Clean data
        df = self._clean_dataframe(df)

        # Create database connection
        conn = sqlite3.connect(db_path)

        try:
            # Create table
            df.to_sql(table_name, conn, if_exists='replace', index=False)

            # Get table info for verification
            cursor = conn.cursor()
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            row_count = cursor.fetchone()[0]

            print(f"✅ Database created: {db_path}")
            print(f"   Table: {table_name}")
            print(f"   Rows: {row_count}")
            print(f"   Columns: {len(df.columns)}")

            return db_path

        finally:
            conn.close()


def main():
    """Command-line interface for database generation."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate SQLite databases from CSV/Excel files")
    parser.add_argument("input_files", nargs="+", help="Input CSV or Excel files")
    parser.add_argument("-o", "--output-dir", default="data", help="Output directory for databases")
    parser.add_argument("-n", "--db-name", help="Database name (for single file)")
    parser.add_argument("-t", "--table-name", help="Table name (for single file)")
    parser.add_argument("--multi-table", action="store_true", help="Create multi-table database from multiple files")

    args = parser.parse_args()

    generator = DatabaseGenerator(args.output_dir)

    try:
        if len(args.input_files) == 1 or not args.multi_table:
            # Single file processing
            file_path = Path(args.input_files[0])

            if file_path.suffix.lower() == '.csv':
                db_path = generator.generate_from_csv(
                    file_path,
                    table_name=args.table_name,
                    db_name=args.db_name
                )
            elif file_path.suffix.lower() in ['.xlsx', '.xls']:
                db_path = generator.generate_from_excel(
                    file_path,
                    table_name=args.table_name,
                    db_name=args.db_name
                )
            else:
                print(f"❌ Unsupported file type: {file_path.suffix}")
                return

            print(f"🎉 Database created successfully: {db_path}")

        else:
            # Multi-file processing
            if not args.db_name:
                args.db_name = "multi_table.db"

            db_path = generator.generate_from_multiple_files(args.input_files, args.db_name)
            print(f"🎉 Multi-table database created successfully: {db_path}")

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())