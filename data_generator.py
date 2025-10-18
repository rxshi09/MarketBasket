"""
Sample Data Generator for MarketBasket Analysis
Generates 5000+ retail transactions with realistic product associations
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import sqlite3

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Product categories and items
PRODUCTS = {
    'Electronics': ['Laptop', 'Smartphone', 'Tablet', 'Headphones', 'Charger', 'Mouse', 'Keyboard', 'Monitor'],
    'Clothing': ['T-Shirt', 'Jeans', 'Dress', 'Sweater', 'Jacket', 'Shoes', 'Hat', 'Belt'],
    'Food': ['Bread', 'Milk', 'Eggs', 'Cheese', 'Butter', 'Cereal', 'Coffee', 'Tea'],
    'Home': ['Pillow', 'Blanket', 'Lamp', 'Vase', 'Candles', 'Mirror', 'Clock', 'Rug'],
    'Sports': ['Tennis Racket', 'Basketball', 'Running Shoes', 'Yoga Mat', 'Dumbbells', 'Water Bottle'],
    'Books': ['Fiction', 'Non-Fiction', 'Cookbook', 'Textbook', 'Magazine', 'Comic'],
    'Beauty': ['Shampoo', 'Soap', 'Lotion', 'Makeup', 'Perfume', 'Razor', 'Toothbrush'],
    'Automotive': ['Oil', 'Tire', 'Battery', 'Air Freshener', 'Car Wash', 'Tool Kit']
}

# Strong associations for realistic patterns
ASSOCIATIONS = {
    ('Bread', 'Butter'): 0.8,
    ('Milk', 'Cereal'): 0.7,
    ('Coffee', 'Milk'): 0.6,
    ('Laptop', 'Mouse'): 0.75,
    ('Smartphone', 'Charger'): 0.9,
    ('Jeans', 'Belt'): 0.6,
    ('T-Shirt', 'Jeans'): 0.5,
    ('Running Shoes', 'Water Bottle'): 0.4,
    ('Shampoo', 'Soap'): 0.7,
    ('Oil', 'Tire'): 0.3,
    ('Pillow', 'Blanket'): 0.6,
    ('Lamp', 'Candles'): 0.4
}

def generate_transactions(num_transactions=5500):
    """Generate realistic retail transactions with associations"""
    transactions = []
    
    for i in range(num_transactions):
        # Random transaction date in the last 6 months
        start_date = datetime.now() - timedelta(days=180)
        random_days = random.randint(0, 180)
        transaction_date = start_date + timedelta(days=random_days)
        
        # Random customer ID
        customer_id = random.randint(1000, 9999)
        
        # Random number of items (1-8 items per transaction)
        num_items = random.choices([1, 2, 3, 4, 5, 6, 7, 8], weights=[10, 20, 25, 20, 15, 5, 3, 2])[0]
        
        # Generate items for this transaction
        items = []
        
        # Start with a random item
        category = random.choice(list(PRODUCTS.keys()))
        first_item = random.choice(PRODUCTS[category])
        items.append(first_item)
        
        # Add more items based on associations and random selection
        for _ in range(num_items - 1):
            # 30% chance to add an associated item
            if random.random() < 0.3 and items:
                associated_items = []
                for item in items:
                    for (item1, item2), prob in ASSOCIATIONS.items():
                        if item == item1 and random.random() < prob:
                            associated_items.append(item2)
                        elif item == item2 and random.random() < prob:
                            associated_items.append(item1)
                
                if associated_items:
                    new_item = random.choice(associated_items)
                    if new_item not in items:
                        items.append(new_item)
                        continue
            
            # Random item from any category
            category = random.choice(list(PRODUCTS.keys()))
            new_item = random.choice(PRODUCTS[category])
            if new_item not in items:
                items.append(new_item)
        
        # Create transaction record
        transaction = {
            'transaction_id': f'TXN_{i+1:06d}',
            'customer_id': customer_id,
            'transaction_date': transaction_date,
            'items': items,
            'total_items': len(items),
            'total_amount': round(random.uniform(10, 500), 2)
        }
        
        transactions.append(transaction)
    
    return transactions

def create_database(transactions):
    """Create SQLite database and populate with transaction data"""
    conn = sqlite3.connect('marketbasket.db')
    cursor = conn.cursor()
    
    # Create transactions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS transactions (
            transaction_id TEXT PRIMARY KEY,
            customer_id INTEGER,
            transaction_date TEXT,
            total_items INTEGER,
            total_amount REAL
        )
    ''')
    
    # Create transaction_items table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS transaction_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id TEXT,
            item_name TEXT,
            FOREIGN KEY (transaction_id) REFERENCES transactions (transaction_id)
        )
    ''')
    
    # Insert transaction data
    for txn in transactions:
        cursor.execute('''
            INSERT INTO transactions (transaction_id, customer_id, transaction_date, total_items, total_amount)
            VALUES (?, ?, ?, ?, ?)
        ''', (txn['transaction_id'], txn['customer_id'], 
              txn['transaction_date'].strftime('%Y-%m-%d %H:%M:%S'), 
              txn['total_items'], txn['total_amount']))
        
        # Insert items for this transaction
        for item in txn['items']:
            cursor.execute('''
                INSERT INTO transaction_items (transaction_id, item_name)
                VALUES (?, ?)
            ''', (txn['transaction_id'], item))
    
    conn.commit()
    conn.close()
    print(f"Database created with {len(transactions)} transactions")

def generate_sample_data():
    """Main function to generate and save sample data"""
    print("Generating sample retail transaction data...")
    transactions = generate_transactions(5500)
    
    # Create database
    create_database(transactions)
    
    # Save as CSV for easy access
    df_transactions = pd.DataFrame(transactions)
    df_transactions.to_csv('transactions.csv', index=False)
    
    # Create items dataset
    all_items = []
    for txn in transactions:
        for item in txn['items']:
            all_items.append({
                'transaction_id': txn['transaction_id'],
                'item_name': item
            })
    
    df_items = pd.DataFrame(all_items)
    df_items.to_csv('transaction_items.csv', index=False)
    
    print(f"Generated {len(transactions)} transactions")
    print(f"Total items: {len(df_items)}")
    print("Files created: marketbasket.db, transactions.csv, transaction_items.csv")
    
    return transactions

if __name__ == "__main__":
    generate_sample_data()

