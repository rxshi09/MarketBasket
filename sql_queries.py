"""
SQL Queries for MarketBasket Data Extraction and Preprocessing
"""

import sqlite3
import pandas as pd

class MarketBasketSQL:
    def __init__(self, db_path='marketbasket.db'):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
    
    def get_transaction_summary(self):
        """Get basic transaction statistics"""
        query = """
        SELECT 
            COUNT(*) as total_transactions,
            COUNT(DISTINCT customer_id) as unique_customers,
            AVG(total_items) as avg_items_per_transaction,
            AVG(total_amount) as avg_transaction_value,
            MIN(transaction_date) as earliest_date,
            MAX(transaction_date) as latest_date
        FROM transactions
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_item_frequency(self):
        """Get frequency of each item"""
        query = """
        SELECT 
            item_name,
            COUNT(*) as frequency,
            ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM transactions), 2) as support_percentage
        FROM transaction_items ti
        JOIN transactions t ON ti.transaction_id = t.transaction_id
        GROUP BY item_name
        ORDER BY frequency DESC
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_transaction_items_matrix(self):
        """Get transaction-item matrix for association rule mining"""
        query = """
        SELECT 
            t.transaction_id,
            ti.item_name
        FROM transactions t
        JOIN transaction_items ti ON t.transaction_id = ti.transaction_id
        ORDER BY t.transaction_id, ti.item_name
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_customer_purchase_patterns(self):
        """Analyze customer purchase patterns"""
        query = """
        SELECT 
            customer_id,
            COUNT(*) as total_transactions,
            SUM(total_items) as total_items_purchased,
            SUM(total_amount) as total_spent,
            AVG(total_amount) as avg_transaction_value,
            MIN(transaction_date) as first_purchase,
            MAX(transaction_date) as last_purchase
        FROM transactions
        GROUP BY customer_id
        ORDER BY total_spent DESC
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_item_combinations(self, min_support=0.03):
        """Get item combinations that appear together frequently"""
        query = """
        WITH item_pairs AS (
            SELECT 
                ti1.item_name as item1,
                ti2.item_name as item2,
                COUNT(*) as co_occurrence
            FROM transaction_items ti1
            JOIN transaction_items ti2 ON ti1.transaction_id = ti2.transaction_id
            WHERE ti1.item_name < ti2.item_name
            GROUP BY ti1.item_name, ti2.item_name
        )
        SELECT 
            item1,
            item2,
            co_occurrence,
            ROUND(co_occurrence * 100.0 / (SELECT COUNT(*) FROM transactions), 2) as support_percentage
        FROM item_pairs
        WHERE co_occurrence >= (SELECT COUNT(*) FROM transactions) * ?
        ORDER BY co_occurrence DESC
        """
        return pd.read_sql_query(query, self.conn, params=(min_support,))
    
    def get_category_analysis(self):
        """Analyze purchases by product category"""
        # This would require a category mapping - simplified version
        query = """
        SELECT 
            CASE 
                WHEN item_name IN ('Laptop', 'Smartphone', 'Tablet', 'Headphones', 'Charger', 'Mouse', 'Keyboard', 'Monitor') THEN 'Electronics'
                WHEN item_name IN ('T-Shirt', 'Jeans', 'Dress', 'Sweater', 'Jacket', 'Shoes', 'Hat', 'Belt') THEN 'Clothing'
                WHEN item_name IN ('Bread', 'Milk', 'Eggs', 'Cheese', 'Butter', 'Cereal', 'Coffee', 'Tea') THEN 'Food'
                WHEN item_name IN ('Pillow', 'Blanket', 'Lamp', 'Vase', 'Candles', 'Mirror', 'Clock', 'Rug') THEN 'Home'
                WHEN item_name IN ('Tennis Racket', 'Basketball', 'Running Shoes', 'Yoga Mat', 'Dumbbells', 'Water Bottle') THEN 'Sports'
                WHEN item_name IN ('Fiction', 'Non-Fiction', 'Cookbook', 'Textbook', 'Magazine', 'Comic') THEN 'Books'
                WHEN item_name IN ('Shampoo', 'Soap', 'Lotion', 'Makeup', 'Perfume', 'Razor', 'Toothbrush') THEN 'Beauty'
                WHEN item_name IN ('Oil', 'Tire', 'Battery', 'Air Freshener', 'Car Wash', 'Tool Kit') THEN 'Automotive'
                ELSE 'Other'
            END as category,
            COUNT(*) as item_count,
            COUNT(DISTINCT ti.transaction_id) as transaction_count
        FROM transaction_items ti
        GROUP BY category
        ORDER BY item_count DESC
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_high_value_transactions(self, min_amount=100):
        """Get high-value transactions for analysis"""
        query = """
        SELECT 
            t.*,
            GROUP_CONCAT(ti.item_name, ', ') as items_list
        FROM transactions t
        JOIN transaction_items ti ON t.transaction_id = ti.transaction_id
        WHERE t.total_amount >= ?
        GROUP BY t.transaction_id
        ORDER BY t.total_amount DESC
        """
        return pd.read_sql_query(query, self.conn, params=(min_amount,))
    
    def close(self):
        """Close database connection"""
        self.conn.close()

# Example usage functions
def run_data_analysis():
    """Run comprehensive data analysis using SQL"""
    sql_analyzer = MarketBasketSQL()
    
    print("=== MARKET BASKET DATA ANALYSIS ===\n")
    
    # Transaction summary
    print("1. Transaction Summary:")
    summary = sql_analyzer.get_transaction_summary()
    print(summary.to_string(index=False))
    print()
    
    # Item frequency
    print("2. Top 20 Most Frequent Items:")
    items = sql_analyzer.get_item_frequency()
    print(items.head(20).to_string(index=False))
    print()
    
    # Customer patterns
    print("3. Top 10 Customers by Spending:")
    customers = sql_analyzer.get_customer_purchase_patterns()
    print(customers.head(10).to_string(index=False))
    print()
    
    # Category analysis
    print("4. Category Analysis:")
    categories = sql_analyzer.get_category_analysis()
    print(categories.to_string(index=False))
    print()
    
    # High-value transactions
    print("5. High-Value Transactions (>$100):")
    high_value = sql_analyzer.get_high_value_transactions()
    print(f"Found {len(high_value)} high-value transactions")
    if len(high_value) > 0:
        print(high_value.head(5)[['transaction_id', 'total_amount', 'items_list']].to_string(index=False))
    
    sql_analyzer.close()

if __name__ == "__main__":
    run_data_analysis()

