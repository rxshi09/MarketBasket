"""
Apriori Algorithm Implementation for MarketBasket Analysis
Using mlxtend library for association rule mining
"""

import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3

class AprioriAnalyzer:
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
        """Find frequent itemsets using Apriori algorithm"""
        print(f"Finding frequent itemsets with minimum support: {min_support}")
        
        self.frequent_itemsets = apriori(
            self.df_encoded, 
            min_support=min_support, 
            use_colnames=True
        )
        
        print(f"Found {len(self.frequent_itemsets)} frequent itemsets")
        return self.frequent_itemsets
    
    def generate_association_rules(self, min_confidence=0.6, min_lift=1.0):
        """Generate association rules from frequent itemsets"""
        if self.frequent_itemsets is None:
            raise ValueError("Must find frequent itemsets first")
        
        print(f"Generating association rules with minimum confidence: {min_confidence}")
        
        self.rules = association_rules(
            self.frequent_itemsets, 
            metric="confidence", 
            min_threshold=min_confidence
        )
        
        # Filter by lift
        self.rules = self.rules[self.rules['lift'] >= min_lift]
        
        print(f"Generated {len(self.rules)} association rules")
        return self.rules
    
    def analyze_rules(self):
        """Analyze and display association rules"""
        if self.rules is None:
            raise ValueError("Must generate rules first")
        
        print("\n=== ASSOCIATION RULES ANALYSIS ===")
        print(f"Total rules found: {len(self.rules)}")
        
        if len(self.rules) == 0:
            print("No association rules found with current parameters.")
            print("Try lowering the minimum confidence threshold.")
            return self.rules
        
        # Convert confidence to numeric if needed
        if self.rules['confidence'].dtype == 'object':
            self.rules['confidence'] = pd.to_numeric(self.rules['confidence'], errors='coerce')
        if self.rules['lift'].dtype == 'object':
            self.rules['lift'] = pd.to_numeric(self.rules['lift'], errors='coerce')
        if self.rules['support'].dtype == 'object':
            self.rules['support'] = pd.to_numeric(self.rules['support'], errors='coerce')
        
        # Top rules by confidence
        print("\nTop 10 Rules by Confidence:")
        top_confidence = self.rules.nlargest(10, 'confidence')
        for idx, rule in top_confidence.iterrows():
            antecedents = ', '.join(list(rule['antecedents']))
            consequents = ', '.join(list(rule['consequents']))
            print(f"{antecedents} -> {consequents}")
            print(f"  Support: {rule['support']:.3f}, Confidence: {rule['confidence']:.3f}, Lift: {rule['lift']:.3f}")
        
        # Top rules by lift
        print("\nTop 10 Rules by Lift:")
        top_lift = self.rules.nlargest(10, 'lift')
        for idx, rule in top_lift.iterrows():
            antecedents = ', '.join(list(rule['antecedents']))
            consequents = ', '.join(list(rule['consequents']))
            print(f"{antecedents} -> {consequents}")
            print(f"  Support: {rule['support']:.3f}, Confidence: {rule['confidence']:.3f}, Lift: {rule['lift']:.3f}")
        
        # Rules with high conviction
        if 'conviction' in self.rules.columns:
            if self.rules['conviction'].dtype == 'object':
                self.rules['conviction'] = pd.to_numeric(self.rules['conviction'], errors='coerce')
            high_conviction = self.rules[self.rules['conviction'] > 2.0]
            if len(high_conviction) > 0:
                print(f"\nRules with High Conviction (>2.0): {len(high_conviction)}")
                for idx, rule in high_conviction.head(5).iterrows():
                    antecedents = ', '.join(list(rule['antecedents']))
                    consequents = ', '.join(list(rule['consequents']))
                    print(f"{antecedents} -> {consequents} (Conviction: {rule['conviction']:.3f})")
        
        return self.rules
    
    def visualize_rules(self, figsize=(15, 10)):
        """Create visualizations for association rules"""
        if self.rules is None:
            raise ValueError("Must generate rules first")
        
        if len(self.rules) == 0:
            print("No association rules to visualize. Try lowering the minimum confidence threshold.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Association Rules Analysis', fontsize=16)
        
        # Support vs Confidence scatter plot
        axes[0, 0].scatter(self.rules['support'], self.rules['confidence'], 
                          c=self.rules['lift'], cmap='viridis', alpha=0.6)
        axes[0, 0].set_xlabel('Support')
        axes[0, 0].set_ylabel('Confidence')
        axes[0, 0].set_title('Support vs Confidence (colored by Lift)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Lift distribution
        axes[0, 1].hist(self.rules['lift'], bins=20, alpha=0.7, color='skyblue')
        axes[0, 1].set_xlabel('Lift')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of Lift Values')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Confidence distribution
        axes[1, 0].hist(self.rules['confidence'], bins=20, alpha=0.7, color='lightgreen')
        axes[1, 0].set_xlabel('Confidence')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Distribution of Confidence Values')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Top rules by lift
        top_rules = self.rules.nlargest(10, 'lift')
        rule_labels = [f"{', '.join(list(rule['antecedents']))} -> {', '.join(list(rule['consequents']))}" 
                      for _, rule in top_rules.iterrows()]
        
        axes[1, 1].barh(range(len(rule_labels)), top_rules['lift'])
        axes[1, 1].set_yticks(range(len(rule_labels)))
        axes[1, 1].set_yticklabels([label[:30] + '...' if len(label) > 30 else label 
                                   for label in rule_labels], fontsize=8)
        axes[1, 1].set_xlabel('Lift')
        axes[1, 1].set_title('Top 10 Rules by Lift')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def get_business_insights(self):
        """Extract business insights from association rules"""
        if self.rules is None:
            raise ValueError("Must generate rules first")
        
        print("\n=== BUSINESS INSIGHTS ===")
        
        if len(self.rules) == 0:
            print("No association rules found to generate business insights.")
            print("Try lowering the minimum confidence threshold to discover more patterns.")
            return self.rules
        
        # Cross-selling opportunities
        print("\n1. Cross-Selling Opportunities:")
        cross_sell = self.rules[self.rules['lift'] > 1.5].nlargest(10, 'confidence')
        if len(cross_sell) > 0:
            for idx, rule in cross_sell.iterrows():
                antecedents = ', '.join(list(rule['antecedents']))
                consequents = ', '.join(list(rule['consequents']))
                print(f"   When customers buy {antecedents}, recommend {consequents}")
                print(f"   (Confidence: {rule['confidence']:.1%}, Lift: {rule['lift']:.2f})")
        else:
            print("   No strong cross-selling opportunities found with current parameters.")
        
        # Bundle recommendations
        print("\n2. Product Bundle Recommendations:")
        bundles = self.rules[(self.rules['lift'] > 1.2) & (self.rules['support'] > 0.05)]
        if len(bundles) > 0:
            for idx, rule in bundles.head(5).iterrows():
                items = list(rule['antecedents']) + list(rule['consequents'])
                print(f"   Bundle: {', '.join(items)}")
                print(f"   (Support: {rule['support']:.1%}, Confidence: {rule['confidence']:.1%})")
        else:
            print("   No strong bundle recommendations found with current parameters.")
        
        # High-impact rules
        print("\n3. High-Impact Rules (High Support + High Confidence):")
        high_impact = self.rules[
            (self.rules['support'] > 0.05) & 
            (self.rules['confidence'] > 0.7)
        ].nlargest(5, 'support')
        
        if len(high_impact) > 0:
            for idx, rule in high_impact.iterrows():
                antecedents = ', '.join(list(rule['antecedents']))
                consequents = ', '.join(list(rule['consequents']))
                print(f"   {antecedents} -> {consequents}")
                print(f"   (Support: {rule['support']:.1%}, Confidence: {rule['confidence']:.1%})")
        else:
            print("   No high-impact rules found with current parameters.")
        
        return self.rules
    
    def save_results(self, filename='apriori_results.csv'):
        """Save association rules to CSV"""
        if self.rules is None:
            raise ValueError("Must generate rules first")
        
        # Prepare rules for export
        rules_export = self.rules.copy()
        rules_export['antecedents'] = rules_export['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules_export['consequents'] = rules_export['consequents'].apply(lambda x: ', '.join(list(x)))
        
        rules_export.to_csv(filename, index=False)
        print(f"Results saved to {filename}")

def run_apriori_analysis():
    """Run complete Apriori analysis"""
    print("=== APRIORI ALGORITHM ANALYSIS ===\n")
    
    # Initialize analyzer
    analyzer = AprioriAnalyzer()
    
    # Load data
    print("Loading transaction data...")
    analyzer.load_data()
    
    # Find frequent itemsets
    print("\nFinding frequent itemsets...")
    analyzer.find_frequent_itemsets(min_support=0.03)
    
    # Generate association rules
    print("\nGenerating association rules...")
    analyzer.generate_association_rules(min_confidence=0.3, min_lift=1.0)
    
    # Analyze rules
    analyzer.analyze_rules()
    
    # Get business insights
    analyzer.get_business_insights()
    
    # Create visualizations
    print("\nCreating visualizations...")
    analyzer.visualize_rules()
    
    # Save results
    analyzer.save_results()
    
    print("\nApriori analysis completed!")

if __name__ == "__main__":
    run_apriori_analysis()

