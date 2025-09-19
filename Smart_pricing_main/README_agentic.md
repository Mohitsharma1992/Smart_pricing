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
python main.py data/your_data.csv --api-key sk-your-key-here
```

### Programmatic Usage

```python
from main import AgenticDataQuerySystem

# Initialize system
system = AgenticDataQuerySystem(
    data_file_path="data/your_data.csv",
    openai_api_key="your-api-key"  # Optional, uses env var if not provided
)

# Process queries
result = system.process_query("What is the average sales by region?")
print(result["human_response"])

# Cleanup
system.cleanup()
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