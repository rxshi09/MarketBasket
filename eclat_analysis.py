"""
Eclat Algorithm Implementation for MarketBasket Analysis
Using mlxtend library for frequent itemset mining
"""

import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import fpgrowth
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3

class EclatAnalyzer:
    def __init__(self, db_path='marketbasket.db'):
        self.db_path = db_path
        self.frequent_itemsets = None
        self.rules = None
        
    def load_data(self):
        """Load transaction data from database"""
        conn = sqlite3.connect(self.db_path)
        
        # Get transaction-item matrix
        query = """
        SELECT 
            t.transaction_id,
            ti.item_name
        FROM transactions t
        JOIN transaction_items ti ON t.transaction_id = ti.transaction_id
        ORDER BY t.transaction_id, ti.item_name
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        # Transform to transaction format
        transactions = df.groupby('transaction_id')['item_name'].apply(list).tolist()
        
        # Encode transactions
        te = TransactionEncoder()
        te_ary = te.fit(transactions).transform(transactions)
        self.df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
        
        print(f"Loaded {len(transactions)} transactions with {len(te.columns_)} unique items")
        return self.df_encoded
    
    def find_frequent_itemsets(self, min_support=0.03):
        """Find frequent itemsets using Eclat (FP-Growth) algorithm"""
        print(f"Finding frequent itemsets using Eclat with minimum support: {min_support}")
        
        # Using FP-Growth as Eclat implementation
        self.frequent_itemsets = fpgrowth(
            self.df_encoded, 
            min_support=min_support, 
            use_colnames=True
        )
        
        print(f"Found {len(self.frequent_itemsets)} frequent itemsets")
        return self.frequent_itemsets
    
    def analyze_frequent_itemsets(self):
        """Analyze frequent itemsets patterns"""
        if self.frequent_itemsets is None:
            raise ValueError("Must find frequent itemsets first")
        
        print("\n=== FREQUENT ITEMSETS ANALYSIS ===")
        
        # Itemset size distribution
        self.frequent_itemsets['itemset_size'] = self.frequent_itemsets['itemsets'].apply(len)
        size_distribution = self.frequent_itemsets['itemset_size'].value_counts().sort_index()
        
        print("\nItemset Size Distribution:")
        for size, count in size_distribution.items():
            print(f"  {size}-itemsets: {count}")
        
        # Top frequent itemsets by support
        print("\nTop 15 Frequent Itemsets by Support:")
        top_itemsets = self.frequent_itemsets.nlargest(15, 'support')
        for idx, itemset in top_itemsets.iterrows():
            items = ', '.join(list(itemset['itemsets']))
            print(f"  {items}: {itemset['support']:.3f}")
        
        # High support itemsets
        high_support = self.frequent_itemsets[self.frequent_itemsets['support'] > 0.1]
        print(f"\nHigh Support Itemsets (>10%): {len(high_support)}")
        for idx, itemset in high_support.iterrows():
            items = ', '.join(list(itemset['itemsets']))
            print(f"  {items}: {itemset['support']:.3f}")
        
        return self.frequent_itemsets
    
    def generate_association_rules_from_itemsets(self, min_confidence=0.6):
        """Generate association rules from frequent itemsets"""
        if self.frequent_itemsets is None:
            raise ValueError("Must find frequent itemsets first")
        
        from mlxtend.frequent_patterns import association_rules
        
        print(f"Generating association rules with minimum confidence: {min_confidence}")
        
        self.rules = association_rules(
            self.frequent_itemsets, 
            metric="confidence", 
            min_threshold=min_confidence
        )
        
        print(f"Generated {len(self.rules)} association rules")
        return self.rules
    
    def compare_with_apriori(self, apriori_rules):
        """Compare Eclat results with Apriori results"""
        if self.rules is None:
            raise ValueError("Must generate rules first")
        
        print("\n=== ECLAT vs APRIORI COMPARISON ===")
        
        # Convert rules to comparable format
        eclat_rules_str = set()
        for _, rule in self.rules.iterrows():
            antecedents = frozenset(rule['antecedents'])
            consequents = frozenset(rule['consequents'])
            rule_str = f"{antecedents} -> {consequents}"
            eclat_rules_str.add(rule_str)
        
        apriori_rules_str = set()
        for _, rule in apriori_rules.iterrows():
            antecedents = frozenset(rule['antecedents'])
            consequents = frozenset(rule['consequents'])
            rule_str = f"{antecedents} -> {consequents}"
            apriori_rules_str.add(rule_str)
        
        # Calculate overlap
        common_rules = eclat_rules_str.intersection(apriori_rules_str)
        eclat_only = eclat_rules_str - apriori_rules_str
        apriori_only = apriori_rules_str - eclat_rules_str
        
        print(f"Total Eclat rules: {len(eclat_rules_str)}")
        print(f"Total Apriori rules: {len(apriori_rules_str)}")
        print(f"Common rules: {len(common_rules)}")
        print(f"Eclat-only rules: {len(eclat_only)}")
        print(f"Apriori-only rules: {len(apriori_only)}")
        
        if len(eclat_only) > 0:
            print("\nEclat-specific rules (top 5):")
            for i, rule in enumerate(list(eclat_only)[:5]):
                print(f"  {i+1}. {rule}")
        
        return {
            'common_rules': len(common_rules),
            'eclat_only': len(eclat_only),
            'apriori_only': len(apriori_only)
        }
    
    def visualize_itemsets(self, figsize=(15, 10)):
        """Create visualizations for frequent itemsets"""
        if self.frequent_itemsets is None:
            raise ValueError("Must find frequent itemsets first")
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Eclat Frequent Itemsets Analysis', fontsize=16)
        
        # Support distribution
        axes[0, 0].hist(self.frequent_itemsets['support'], bins=20, alpha=0.7, color='skyblue')
        axes[0, 0].set_xlabel('Support')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Support Values')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Itemset size distribution
        size_counts = self.frequent_itemsets['itemset_size'].value_counts().sort_index()
        axes[0, 1].bar(size_counts.index, size_counts.values, alpha=0.7, color='lightgreen')
        axes[0, 1].set_xlabel('Itemset Size')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('Itemset Size Distribution')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Top itemsets by support
        top_itemsets = self.frequent_itemsets.nlargest(10, 'support')
        itemset_labels = [', '.join(list(itemset)) for itemset in top_itemsets['itemsets']]
        axes[1, 0].barh(range(len(itemset_labels)), top_itemsets['support'])
        axes[1, 0].set_yticks(range(len(itemset_labels)))
        axes[1, 0].set_yticklabels([label[:30] + '...' if len(label) > 30 else label 
                                   for label in itemset_labels], fontsize=8)
        axes[1, 0].set_xlabel('Support')
        axes[1, 0].set_title('Top 10 Itemsets by Support')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Support vs Itemset Size
        axes[1, 1].scatter(self.frequent_itemsets['itemset_size'], 
                          self.frequent_itemsets['support'], 
                          alpha=0.6, color='red')
        axes[1, 1].set_xlabel('Itemset Size')
        axes[1, 1].set_ylabel('Support')
        axes[1, 1].set_title('Support vs Itemset Size')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def get_itemset_insights(self):
        """Extract business insights from frequent itemsets"""
        if self.frequent_itemsets is None:
            raise ValueError("Must find frequent itemsets first")
        
        print("\n=== ITEMSET BUSINESS INSIGHTS ===")
        
        # Most frequent individual items
        single_items = self.frequent_itemsets[self.frequent_itemsets['itemset_size'] == 1]
        print("\n1. Most Popular Individual Items:")
        for idx, item in single_items.nlargest(10, 'support').iterrows():
            item_name = list(item['itemsets'])[0]
            print(f"   {item_name}: {item['support']:.1%} of transactions")
        
        # Most frequent pairs
        pairs = self.frequent_itemsets[self.frequent_itemsets['itemset_size'] == 2]
        if len(pairs) > 0:
            print("\n2. Most Popular Item Pairs:")
            for idx, pair in pairs.nlargest(10, 'support').iterrows():
                items = ', '.join(list(pair['itemsets']))
                print(f"   {items}: {pair['support']:.1%} of transactions")
        
        # Most frequent triplets
        triplets = self.frequent_itemsets[self.frequent_itemsets['itemset_size'] == 3]
        if len(triplets) > 0:
            print("\n3. Most Popular Item Triplets:")
            for idx, triplet in triplets.nlargest(5, 'support').iterrows():
                items = ', '.join(list(triplet['itemsets']))
                print(f"   {items}: {triplet['support']:.1%} of transactions")
        
        # High-value itemsets (high support)
        high_support = self.frequent_itemsets[self.frequent_itemsets['support'] > 0.1]
        print(f"\n4. High-Value Itemsets (Support > 10%): {len(high_support)}")
        for idx, itemset in high_support.iterrows():
            items = ', '.join(list(itemset['itemsets']))
            print(f"   {items}: {itemset['support']:.1%}")
        
        return self.frequent_itemsets
    
    def save_results(self, filename='eclat_results.csv'):
        """Save frequent itemsets to CSV"""
        if self.frequent_itemsets is None:
            raise ValueError("Must find frequent itemsets first")
        
        # Prepare itemsets for export
        itemsets_export = self.frequent_itemsets.copy()
        itemsets_export['itemsets'] = itemsets_export['itemsets'].apply(lambda x: ', '.join(list(x)))
        
        itemsets_export.to_csv(filename, index=False)
        print(f"Results saved to {filename}")

def run_eclat_analysis():
    """Run complete Eclat analysis"""
    print("=== ECLAT ALGORITHM ANALYSIS ===\n")
    
    # Initialize analyzer
    analyzer = EclatAnalyzer()
    
    # Load data
    print("Loading transaction data...")
    analyzer.load_data()
    
    # Find frequent itemsets
    print("\nFinding frequent itemsets...")
    analyzer.find_frequent_itemsets(min_support=0.03)
    
    # Analyze itemsets
    analyzer.analyze_frequent_itemsets()
    
    # Generate association rules
    print("\nGenerating association rules...")
    analyzer.generate_association_rules_from_itemsets(min_confidence=0.6)
    
    # Get business insights
    analyzer.get_itemset_insights()
    
    # Create visualizations
    print("\nCreating visualizations...")
    analyzer.visualize_itemsets()
    
    # Save results
    analyzer.save_results()
    
    print("\nEclat analysis completed!")

if __name__ == "__main__":
    run_eclat_analysis()

