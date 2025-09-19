import sys
sys.path.append('.')
import pandas as pd
from src.agents.query_agent import plan_to_sql
from src.agents.text_to_python import Plan

# Test the plan_to_sql function
df = pd.read_csv('data/unsecured_lending_dummy_1000_readable_with_deciles.csv')
df['customer_id'] = df['customer_id'].astype(str)

# Create a test plan similar to what was shown in the user's output
plan = Plan(action='aggregate', params={'metric': 'Payment_Month_1', 'groups': ['segment'], 'agg': 'count'})

print('Test Plan:', plan)
sql = plan_to_sql(plan, df)
print('Generated SQL:', sql)

# Test execution
import sqlite3
conn = sqlite3.connect(':memory:')
df.to_sql('data_table', conn, if_exists='replace', index=False)

result = pd.read_sql_query(sql, conn)
print('Query Result:')
print(result)

conn.close()