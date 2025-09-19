# Agentic Data Query System

A modular agentic system that allows users to query data using natural language, automatically generating SQL queries and providing human-readable responses.

## Architecture

The system is built with a modular agentic flow:

### 1. Data Ingestion Agent (`data_ingestion.py`)
- **Purpose**: Load data from CSV/Excel files and create SQLite database
- **Responsibilities**:
  - Load and preprocess data
  - Handle data type conversions
  - Create SQLite database
  - Provide schema information

### 2. OpenAI Connector (`openai_connector.py`)
- **Purpose**: Handle all OpenAI API interactions
- **Features**:
  - Robust error handling and retry logic
  - Text generation using GPT models
  - Token estimation
  - Prompt formatting for SQL generation
  - Human-readable response generation

### 3. SQL Agent (`sql_agent.py`)
- **Purpose**: Core agent that orchestrates SQL query generation and execution
- **Components**:
  - LangChain SQL agent setup
  - Query processing pipeline
  - Result formatting
  - Integration with OpenAI for natural language responses

### 4. Main Orchestrator (`main.py`)
- **Purpose**: Coordinates the entire agentic pipeline
- **Features**:
  - System initialization
  - Component setup
  - Query processing orchestration
  - Command-line interface

### 5. Database Generator (`database_generator.py`)
- **Purpose**: Create SQLite databases from CSV/Excel files
- **Features**:
  - Automatic data type detection
  - Support for CSV and Excel files
  - Data cleaning and preprocessing
  - Multi-table database creation
  - Command-line interface
  - Progress tracking and error handling

## Installation

1. Install dependencies:
```bash
pip install -r requirements_agentic.txt
```

2. Set up OpenAI API key:
```bash
export OPENAI_API_KEY="your-api-key-here"
```
Or create a `.env` file with:
```
OPENAI_API_KEY=your-api-key-here
```

## Usage

### Command Line Interface

```bash
# Basic usage with CSV file
python main.py data/your_data.csv

# With custom database path
python main.py data/your_data.csv --db-path data/my_database.db

# With explicit API key
python main.py --api-key sk-your-key-here
```

### Programmatic Usage

```python
from main import AgenticDataQuerySystem

# Initialize system (connects to existing database)
system = AgenticDataQuerySystem(
    openai_api_key="your-api-key"  # Optional, uses env var if not provided
)

# Process queries
result = system.process_query("What is the average sales by region?")
print(result["human_response"])

# Cleanup
system.cleanup()
```

## Database Generator Usage

### Command Line

```bash
# Generate database from CSV
python database_generator.py data/your_data.csv

# Generate with custom names
python database_generator.py data/sales.csv --table-name sales_data --db-name sales.db

# Generate from Excel
python database_generator.py data/inventory.xlsx

# Create multi-table database
python database_generator.py data/*.csv --multi-table --db-name combined.db

# Specify output directory
python database_generator.py data/input.csv --output-dir databases/
```

### Programmatic Usage

```python
from database_generator import DatabaseGenerator

# Initialize generator
gen = DatabaseGenerator(output_dir="data")

# Generate from CSV
db_path = gen.generate_from_csv(
    "data/customers.csv",
    table_name="customers",
    db_name="customers.db"
)

# Generate from Excel
db_path = gen.generate_from_excel(
    "data/sales.xlsx",
    sheet_name="Sheet1",
    table_name="sales"
)

# Generate multi-table database
db_path = gen.generate_from_multiple_files([
    "data/customers.csv",
    "data/orders.xlsx"
], db_name="business.db")
```

## Complete Workflow

### Step 1: Generate Database from Raw Files
```bash
# Create database from your CSV/Excel files
python database_generator.py data/your_data.csv --db-name my_database.db
```

### Step 2: Configure Data Ingestion
The `data_ingestion.py` will automatically connect to `data/my_database.db` (or specify custom path).

### Step 3: Run Agentic Queries
```bash
# Set API key
export OPENAI_API_KEY="your-key-here"

# Run the agentic system
python main.py

# Or use programmatically
from main import AgenticDataQuerySystem
system = AgenticDataQuerySystem()
result = system.process_query("What are the top 5 customers by revenue?")
print(result["human_response"])
```

## Agentic Flow

1. **Data Loading**: CSV/Excel file is loaded and converted to SQLite database
2. **Schema Analysis**: Database schema is extracted and formatted for the LLM
3. **Query Processing**:
   - User query + schema → SQL generation (via LangChain agent)
   - SQL query execution on database
   - Raw results → Human-readable format (via GPT)
4. **Response**: Natural language answer returned to user

## Key Features

- **Modular Design**: Each component can be used independently
- **Error Handling**: Robust error handling with retries
- **Flexible Data Sources**: Support for CSV and Excel files
- **Natural Language Interface**: Query data using plain English
- **Human-Readable Responses**: GPT-powered natural language answers
- **Memory Efficient**: Uses SQLite for data storage
- **Extensible**: Easy to add new data sources or LLM providers

## Configuration

### Environment Variables
- `OPENAI_API_KEY`: Your OpenAI API key
- `OPENAI_MODEL`: GPT model to use (default: gpt-4)

### Supported File Formats
- CSV files (`.csv`)
- Excel files (`.xlsx`, `.xls`)

### Database Options
- In-memory database (default): `:memory:`
- File-based database: `path/to/database.db`

## Development

### Project Structure
```
agentic_data_query/
├── data_ingestion.py      # Data loading and DB creation
├── openai_connector.py    # OpenAI API wrapper
├── sql_agent.py          # LangChain SQL agent
├── main.py               # Main orchestrator
├── requirements_agentic.txt  # Dependencies
└── README.md             # This file
```

### Adding New Features

1. **New Data Sources**: Extend `DataIngestionAgent` class
2. **New LLM Providers**: Create new connector class similar to `OpenAIConnector`
3. **Custom Agents**: Extend `SQLAgent` for different query types

## Error Handling

The system includes comprehensive error handling for:
- File not found errors
- API authentication failures
- Rate limiting
- Database connection issues
- Invalid SQL queries

## Performance Considerations

- Uses SQLite for efficient data storage
- Implements connection pooling
- Caches schema information
- Supports streaming responses for large datasets

## Security

- API keys should be stored securely (environment variables)
- Input validation for file paths and user queries
- SQL injection prevention through parameterized queries