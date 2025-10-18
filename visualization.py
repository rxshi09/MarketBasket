"""
Advanced Visualizations for MarketBasket Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sqlite3
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

class MarketBasketVisualizer:
    def __init__(self, db_path='marketbasket.db'):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        
    def create_dashboard(self):
        """Create comprehensive dashboard with all visualizations"""
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'Transaction Volume Over Time',
                'Top 15 Most Frequent Items',
                'Customer Spending Distribution',
                'Category Analysis',
                'Transaction Size Distribution',
                'High-Value Transaction Analysis'
            ],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 1. Transaction volume over time
        time_data = self.get_transaction_timeline()
        fig.add_trace(
            go.Scatter(x=time_data['date'], y=time_data['transaction_count'], 
                      mode='lines+markers', name='Daily Transactions'),
            row=1, col=1
        )
        
        # 2. Top frequent items
        item_freq = self.get_item_frequency()
        fig.add_trace(
            go.Bar(x=item_freq.head(15)['frequency'], 
                  y=item_freq.head(15)['item_name'],
                  orientation='h', name='Item Frequency'),
            row=1, col=2
        )
        
        # 3. Customer spending distribution
        customer_data = self.get_customer_analysis()
        fig.add_trace(
            go.Histogram(x=customer_data['total_spent'], name='Customer Spending'),
            row=2, col=1
        )
        
        # 4. Category analysis
        category_data = self.get_category_analysis()
        fig.add_trace(
            go.Pie(labels=category_data['category'], values=category_data['item_count'],
                  name='Category Distribution'),
            row=2, col=2
        )
        
        # 5. Transaction size distribution
        txn_size = self.get_transaction_size_distribution()
        fig.add_trace(
            go.Bar(x=txn_size['items_count'], y=txn_size['transaction_count'],
                  name='Transaction Size'),
            row=3, col=1
        )
        
        # 6. High-value transactions
        high_value = self.get_high_value_analysis()
        fig.add_trace(
            go.Scatter(x=high_value['total_amount'], y=high_value['total_items'],
                      mode='markers', name='High-Value Transactions'),
            row=3, col=2
        )
        
        fig.update_layout(height=1200, showlegend=False, 
                         title_text="MarketBasket Analysis Dashboard")
        fig.show()
    
    def create_association_rules_network(self, rules, top_n=20):
        """Create network visualization of association rules"""
        import networkx as nx
        
        # Create network graph
        G = nx.DiGraph()
        
        # Add nodes and edges
        for idx, rule in rules.head(top_n).iterrows():
            antecedents = list(rule['antecedents'])
            consequents = list(rule['consequents'])
            
            for ant in antecedents:
                for cons in consequents:
                    G.add_edge(ant, cons, 
                              weight=rule['confidence'],
                              support=rule['support'],
                              lift=rule['lift'])
        
        # Create plotly network
        pos = nx.spring_layout(G, k=3, iterations=50)
        
        edge_x = []
        edge_y = []
        edge_info = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
            edge_data = G[edge[0]][edge[1]]
            edge_info.append(f"Confidence: {edge_data['weight']:.3f}<br>"
                           f"Support: {edge_data['support']:.3f}<br>"
                           f"Lift: {edge_data['lift']:.3f}")
        
        node_x = []
        node_y = []
        node_text = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_text.append(node)
        
        # Create network plot
        fig = go.Figure()
        
        # Add edges
        fig.add_trace(go.Scatter(x=edge_x, y=edge_y,
                               line=dict(width=2, color='#888'),
                               hoverinfo='none',
                               mode='lines'))
        
        # Add nodes
        fig.add_trace(go.Scatter(x=node_x, y=node_y,
                               mode='markers+text',
                               hoverinfo='text',
                               text=node_text,
                               textposition="middle center",
                               marker=dict(size=20, color='lightblue',
                                         line=dict(width=2, color='darkblue'))))
        
        fig.update_layout(title="Association Rules Network",
                         showlegend=False,
                         hovermode='closest',
                         margin=dict(b=20,l=5,r=5,t=40),
                         annotations=[ dict(
                             text="Network visualization of association rules",
                             showarrow=False,
                             xref="paper", yref="paper",
                             x=0.005, y=-0.002,
                             xanchor='left', yanchor='bottom',
                             font=dict(color="black", size=12)
                         )],
                         xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                         yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
        
        fig.show()
    
    def create_support_confidence_plot(self, rules):
        """Create support vs confidence scatter plot with lift coloring"""
        fig = px.scatter(rules, x='support', y='confidence', 
                        color='lift', size='conviction',
                        hover_data=['antecedents', 'consequents'],
                        title='Association Rules: Support vs Confidence',
                        labels={'support': 'Support', 'confidence': 'Confidence'})
        
        fig.update_layout(
            xaxis_title="Support",
            yaxis_title="Confidence",
            coloraxis_colorbar_title="Lift"
        )
        
        fig.show()
    
    def create_itemset_heatmap(self, frequent_itemsets):
        """Create heatmap of frequent itemsets"""
        # Create itemset matrix
        items = set()
        for itemset in frequent_itemsets['itemsets']:
            items.update(itemset)
        
        items = sorted(list(items))
        matrix = np.zeros((len(items), len(items)))
        
        for idx, row in frequent_itemsets.iterrows():
            itemset = list(row['itemsets'])
            if len(itemset) == 2:
                i, j = items.index(itemset[0]), items.index(itemset[1])
                matrix[i, j] = row['support']
                matrix[j, i] = row['support']
        
        fig = go.Figure(data=go.Heatmap(
            z=matrix,
            x=items,
            y=items,
            colorscale='Blues',
            hoverongaps=False
        ))
        
        fig.update_layout(
            title='Frequent Itemsets Heatmap',
            xaxis_title="Items",
            yaxis_title="Items"
        )
        
        fig.show()
    
    def create_temporal_analysis(self):
        """Create temporal analysis of transactions"""
        query = """
        SELECT 
            DATE(transaction_date) as date,
            COUNT(*) as transaction_count,
            AVG(total_amount) as avg_amount,
            AVG(total_items) as avg_items
        FROM transactions
        GROUP BY DATE(transaction_date)
        ORDER BY date
        """
        
        df = pd.read_sql_query(query, self.conn)
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=['Daily Transaction Volume', 'Average Transaction Value'],
            specs=[[{"secondary_y": False}], [{"secondary_y": False}]]
        )
        
        # Transaction volume
        fig.add_trace(
            go.Scatter(x=df['date'], y=df['transaction_count'], 
                      mode='lines+markers', name='Daily Transactions'),
            row=1, col=1
        )
        
        # Average transaction value
        fig.add_trace(
            go.Scatter(x=df['date'], y=df['avg_amount'], 
                      mode='lines+markers', name='Avg Transaction Value'),
            row=2, col=1
        )
        
        fig.update_layout(height=800, title_text="Temporal Analysis of Transactions")
        fig.show()
    
    def create_customer_segmentation(self):
        """Create customer segmentation analysis"""
        query = """
        SELECT 
            customer_id,
            COUNT(*) as transaction_count,
            SUM(total_amount) as total_spent,
            AVG(total_amount) as avg_transaction_value,
            MAX(transaction_date) as last_purchase
        FROM transactions
        GROUP BY customer_id
        """
        
        df = pd.read_sql_query(query, self.conn)
        
        # Create RFM-like segments
        df['recency'] = (pd.to_datetime('now') - pd.to_datetime(df['last_purchase'])).dt.days
        df['frequency'] = df['transaction_count']
        df['monetary'] = df['total_spent']
        
        # Segment customers
        df['segment'] = 'Low Value'
        df.loc[(df['frequency'] >= df['frequency'].quantile(0.5)) & 
               (df['monetary'] >= df['monetary'].quantile(0.5)), 'segment'] = 'High Value'
        df.loc[(df['frequency'] >= df['frequency'].quantile(0.5)) & 
               (df['monetary'] < df['monetary'].quantile(0.5)), 'segment'] = 'Frequent'
        df.loc[(df['frequency'] < df['frequency'].quantile(0.5)) & 
               (df['monetary'] >= df['monetary'].quantile(0.5)), 'segment'] = 'Big Spenders'
        
        # Create visualization
        fig = px.scatter(df, x='frequency', y='monetary', color='segment',
                        size='recency', hover_data=['customer_id', 'transaction_count'],
                        title='Customer Segmentation Analysis',
                        labels={'frequency': 'Transaction Frequency',
                               'monetary': 'Total Amount Spent'})
        
        fig.show()
        
        return df
    
    # Helper methods for data extraction
    def get_transaction_timeline(self):
        query = """
        SELECT 
            DATE(transaction_date) as date,
            COUNT(*) as transaction_count
        FROM transactions
        GROUP BY DATE(transaction_date)
        ORDER BY date
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_item_frequency(self):
        query = """
        SELECT 
            item_name,
            COUNT(*) as frequency
        FROM transaction_items
        GROUP BY item_name
        ORDER BY frequency DESC
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_customer_analysis(self):
        query = """
        SELECT 
            customer_id,
            SUM(total_amount) as total_spent,
            COUNT(*) as transaction_count
        FROM transactions
        GROUP BY customer_id
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_category_analysis(self):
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
            COUNT(*) as item_count
        FROM transaction_items
        GROUP BY category
        ORDER BY item_count DESC
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_transaction_size_distribution(self):
        query = """
        SELECT 
            total_items as items_count,
            COUNT(*) as transaction_count
        FROM transactions
        GROUP BY total_items
        ORDER BY total_items
        """
        return pd.read_sql_query(query, self.conn)
    
    def get_high_value_analysis(self):
        query = """
        SELECT 
            total_amount,
            total_items,
            transaction_id
        FROM transactions
        WHERE total_amount > 100
        ORDER BY total_amount DESC
        """
        return pd.read_sql_query(query, self.conn)
    
    def close(self):
        """Close database connection"""
        self.conn.close()

def create_all_visualizations():
    """Create all visualizations for the project"""
    print("Creating comprehensive visualizations...")
    
    visualizer = MarketBasketVisualizer()
    
    # Create dashboard
    print("Creating main dashboard...")
    visualizer.create_dashboard()
    
    # Create temporal analysis
    print("Creating temporal analysis...")
    visualizer.create_temporal_analysis()
    
    # Create customer segmentation
    print("Creating customer segmentation...")
    visualizer.create_customer_segmentation()
    
    visualizer.close()
    print("All visualizations created!")

if __name__ == "__main__":
    create_all_visualizations()

