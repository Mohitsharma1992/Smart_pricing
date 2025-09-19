-- Example SQLite database creation script
-- This creates a simple test database with sample data

-- Create a test table
CREATE TABLE IF NOT EXISTS test_customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT,
    age INTEGER,
    city TEXT
);

-- Insert some sample data
INSERT INTO test_customers (name, email, age, city) VALUES
('John Doe', 'john@example.com', 30, 'New York'),
('Jane Smith', 'jane@example.com', 25, 'Los Angeles'),
('Bob Johnson', 'bob@example.com', 35, 'Chicago'),
('Alice Brown', 'alice@example.com', 28, 'Houston'),
('Charlie Wilson', 'charlie@example.com', 42, 'Phoenix');

-- Create another table
CREATE TABLE IF NOT EXISTS test_orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    product_name TEXT,
    quantity INTEGER,
    price REAL,
    order_date DATE,
    FOREIGN KEY (customer_id) REFERENCES test_customers(id)
);

-- Insert sample orders
INSERT INTO test_orders (customer_id, product_name, quantity, price, order_date) VALUES
(1, 'Laptop', 1, 999.99, '2024-01-15'),
(2, 'Mouse', 2, 25.50, '2024-01-16'),
(3, 'Keyboard', 1, 75.00, '2024-01-17'),
(1, 'Monitor', 1, 299.99, '2024-01-18'),
(4, 'Headphones', 1, 149.99, '2024-01-19');

-- Create an index for better performance
CREATE INDEX IF NOT EXISTS idx_customer_city ON test_customers(city);
CREATE INDEX IF NOT EXISTS idx_order_date ON test_orders(order_date);