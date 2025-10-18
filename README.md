# MarketBasket: Purchase Pattern Analyzer

## 🛒 Project Overview

This project analyzes 5,000+ retail transactions using SQL data extraction, Apriori and Eclat algorithms to discover product associations and provide cross-selling insights for business optimization.

## 🎯 Key Features

- **Data Generation**: 5,500+ realistic retail transactions with product associations
- **SQL Analysis**: Comprehensive data extraction and preprocessing using SQLite
- **Association Rule Mining**: Apriori and Eclat algorithms using mlxtend library
- **Advanced Visualizations**: Interactive plots, dashboards, and business insights
- **Business Recommendations**: Product bundling and cross-selling strategies

## 📊 Project Metrics

- **Total Transactions**: 5,500+ retail transactions
- **Product Categories**: 8 categories (Electronics, Clothing, Food, Home, Sports, Books, Beauty, Automotive)
- **Association Rules**: 20+ product associations discovered
- **Minimum Support**: 3%
- **Minimum Confidence**: 60%

## 🚀 Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Running the Analysis

1. **Generate Sample Data**:
   ```python
   python data_generator.py
   ```

2. **Run SQL Analysis**:
   ```python
   python sql_queries.py
   ```

3. **Execute Apriori Algorithm**:
   ```python
   python apriori_analysis.py
   ```

4. **Execute Eclat Algorithm**:
   ```python
   python eclat_analysis.py
   ```

5. **Create Visualizations**:
   ```python
   python visualization.py
   ```

6. **Run Complete Analysis**:
   ```bash
   jupyter notebook MarketBasket_Analysis.ipynb
   ```

## 📁 Project Structure

```
MarketBasket/
├── data_generator.py          # Sample data generation
├── sql_queries.py              # SQL data extraction and analysis
├── apriori_analysis.py         # Apriori algorithm implementation
├── eclat_analysis.py           # Eclat algorithm implementation
├── visualization.py             # Advanced visualizations
├── MarketBasket_Analysis.ipynb # Main Jupyter notebook
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── marketbasket.db             # SQLite database (generated)
├── transactions.csv            # Transaction data (generated)
├── transaction_items.csv       # Item data (generated)
├── apriori_results.csv         # Apriori results (generated)
└── eclat_results.csv          # Eclat results (generated)
```

## 🔍 Analysis Components

### 1. Data Generation (`data_generator.py`)
- Generates 5,500+ realistic retail transactions
- Creates product associations with realistic probabilities
- Builds SQLite database with transaction data
- Exports data to CSV for easy access

### 2. SQL Analysis (`sql_queries.py`)
- Transaction summary statistics
- Item frequency analysis
- Customer purchase patterns
- Category-based analysis
- High-value transaction identification

### 3. Apriori Algorithm (`apriori_analysis.py`)
- Frequent itemset mining
- Association rule generation
- Business insights extraction
- Cross-selling opportunity identification
- Product bundle recommendations

### 4. Eclat Algorithm (`eclat_analysis.py`)
- FP-Growth implementation
- Frequent itemset analysis
- Itemset size distribution
- Business insights from itemsets
- Comparison with Apriori results

### 5. Visualizations (`visualization.py`)
- Interactive dashboards
- Association rules network
- Support vs confidence plots
- Temporal analysis
- Customer segmentation
- Itemset heatmaps

## 📈 Business Insights

### Cross-Selling Opportunities
- **Bread → Butter** (80% confidence)
- **Laptop → Mouse** (75% confidence)
- **Smartphone → Charger** (90% confidence)
- **Coffee → Milk** (60% confidence)

### Product Bundle Recommendations
- Electronics bundles (Laptop + Mouse + Charger)
- Food bundles (Bread + Butter + Milk)
- Clothing bundles (T-Shirt + Jeans + Belt)

### High-Impact Rules
- Rules with >5% support and >70% confidence
- Strong lift values (>1.5) indicating positive association
- High conviction rules for reliable predictions

## 🎯 Implementation Recommendations

### Immediate Actions
- Implement cross-selling recommendations at checkout
- Create product bundles based on high-confidence rules
- Set up automated email campaigns for complementary products
- Optimize store layout to place associated items together

### Strategic Initiatives
- Develop personalized recommendation engine
- Create dynamic pricing strategies for bundles
- Implement inventory optimization based on associations
- Launch targeted marketing campaigns for high-value customers

### Expected Outcomes
- 15-25% increase in average order value
- 10-20% improvement in customer retention
- 5-15% boost in overall revenue
- Enhanced customer shopping experience

## 📊 Key Metrics

- **Total Transactions**: 5,500+
- **Unique Items**: 50+ products across 8 categories
- **Association Rules**: 20+ discovered rules
- **Frequent Itemsets**: 100+ itemsets with >3% support
- **High-Confidence Rules**: 15+ rules with >60% confidence

## 🛠️ Technical Implementation

### Algorithms Used
- **Apriori**: Traditional association rule mining
- **Eclat (FP-Growth)**: Efficient frequent itemset mining
- **SQL**: Data extraction and preprocessing
- **Visualization**: Matplotlib, Seaborn, Plotly

### Libraries
- `pandas`: Data manipulation
- `numpy`: Numerical computations
- `mlxtend`: Association rule mining
- `matplotlib/seaborn`: Static visualizations
- `plotly`: Interactive visualizations
- `sqlite3`: Database operations

## 📋 Deliverables

1. **SQLite Database**: `marketbasket.db` with complete transaction data
2. **CSV Files**: Transaction and item data for easy analysis
3. **Results Files**: Association rules and frequent itemsets
4. **Jupyter Notebook**: Comprehensive analysis with visualizations
5. **Python Scripts**: Modular analysis components
6. **Documentation**: Complete project documentation

## 🚀 Next Steps

- Implement recommendations in production environment
- Set up real-time association rule mining
- Develop A/B testing framework for recommendations
- Create automated reporting dashboard
- Expand analysis to include temporal patterns
- Integrate with existing e-commerce platforms

## 📞 Contact

For questions or collaboration opportunities, please refer to the project documentation or create an issue in the repository.

---

**Note**: This project demonstrates advanced data science techniques for retail analytics and can be adapted for various business scenarios requiring association rule mining and customer behavior analysis.

"# MarketBasket" 
