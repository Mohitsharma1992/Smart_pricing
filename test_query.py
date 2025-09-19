import sys
sys.path.append('.')
import pandas as pd
import sqlite3
from src.agents.query_agent import generate_sql_query, execute_sql_query, summarize_result_in_3_lines

print('🧠 Testing complete query pipeline with DeepSeek R1:8B...')

# Load data with proper types
df = pd.read_csv('data/unsecured_lending_dummy_1000_readable_with_deciles.csv')
df['customer_id'] = df['customer_id'].astype(str)
df['BT_Holder_Flag'] = df['BT_Holder_Flag'].astype(bool)
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
df[numeric_cols] = df[numeric_cols].astype('float32')

print(f'✅ Data loaded and converted, shape: {df.shape}')

# Create database connection
conn = sqlite3.connect(':memory:')
df.to_sql('data_table', conn, if_exists='replace', index=False)
print('✅ Database created')

# Test the query pipeline
query = 'What is the average payment?'
print(f'\\n🔍 Testing: "{query}"')

# Generate SQL
sql = generate_sql_query(query, df)
print(f'   SQL: {sql}')

# Execute query
result = execute_sql_query(conn, sql)
print(f'   Result shape: {result.shape}')
if not result.empty:
    print(f'   Result: {result.iloc[0, 0] if len(result) == 1 and len(result.columns) == 1 else result.head()}')

# Summarize
summary = summarize_result_in_3_lines(result, query)
print(f'   Summary: {summary}')

conn.close()
print('\\n✅ Test completed successfully!')