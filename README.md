# Copper Market Intelligence Assistant

A complete end-to-end data science and AI project for commodities desk analytics, demonstrating professional-grade data engineering, financial engineering, machine learning, and visualization capabilities.

## 🎯 Project Overview

This system provides actionable market intelligence for copper traders by:
- **Extracting** market data from multiple sources (copper futures, USD Index, forward curve)
- **Engineering** financial features (volatility, momentum, moving averages, forward slope)
- **Detecting** market regimes using unsupervised machine learning (Expansion, Transition, Stress)
- **Generating** risk signals to inform position sizing and hedging decisions
- **Visualizing** insights through an interactive Streamlit dashboard

## 📊 Economic Intuition

### Why Copper?

Copper is known as **"Dr. Copper"** for its ability to predict economic health:
- **Industrial Demand**: Used in construction, electronics, power generation, and transportation
- **Global Growth Proxy**: Price movements reflect worldwide economic activity
- **Supply Constraints**: Limited by mining capacity in Chile, Peru, and other major producers
- **Macro Sensitivity**: Responds to USD strength, interest rates, and growth expectations

### Market Regimes Approach

Rather than attempting to predict prices (which is unreliable), this system identifies **market regimes** - distinct behavioral states that persist over time:

#### 🟢 Expansion
- **Characteristics**: Low volatility, positive momentum, stable uptrend
- **Economic Context**: Strong global growth, healthy demand, supply-demand balance
- **Trading Implications**: Favorable for long positions, lower hedging requirements
- **Risk Level**: **Low**

#### 🟡 Transition
- **Characteristics**: Mixed signals, moderate volatility, uncertain direction
- **Economic Context**: Shifting fundamentals, policy uncertainty, regime change in progress
- **Trading Implications**: Reduce position size, monitor closely, prepare for volatility
- **Risk Level**: **Medium**

#### 🔴 Stress
- **Characteristics**: High volatility, negative momentum, downward pressure
- **Economic Context**: Economic slowdown, supply shocks, risk-off sentiment
- **Trading Implications**: Defensive positioning, increase hedging, reduce exposure
- **Risk Level**: **High**

### Key Market Drivers

1. **Volatility**: Measures market uncertainty and potential regime shifts
2. **Momentum**: Indicates trend strength and market conviction
3. **Moving Averages**: Identify long-term trends and reversals (Golden/Death Cross)
4. **Forward Curve**: Contango vs. backwardation signals supply-demand balance
5. **USD Index**: Inverse correlation (strong dollar → lower commodity prices)
6. **Stock Levels**: Physical supply constraints (not fully implemented in demo)

## 🤖 How AI/ML is Used

### Unsupervised Learning for Regime Detection

This project uses **clustering algorithms** (KMeans or Gaussian Mixture Models) to identify natural groupings in market behavior:

- **Input Features**: Normalized volatility, momentum, moving averages, forward slope, USD Index
- **Algorithm**: Gaussian Mixture Model (GMM) with 3 components
- **Output**: Probabilistic regime assignments for each trading day
- **Interpretation**: Clusters are mapped to economic regimes based on their characteristics

### Why Clustering (Not Prediction)?

❌ **What we DON'T do**: Predict future copper prices with ML
- Price prediction is extremely difficult and unreliable
- Markets are non-stationary and influenced by countless factors
- Overfitting is a major risk

✅ **What we DO**: Identify current market conditions
- Regime detection is more robust and actionable
- Helps traders adapt strategies to current environment
- Provides risk management framework
- Pattern recognition, not fortune telling

### ML Pipeline

```
Raw Data → Feature Engineering → Normalization → GMM Clustering → Regime Interpretation → Risk Signals
```

## 🏗️ Project Structure

```
copper_market_intelligence/
├── data/
│   └── copper.duckdb          # DuckDB database (created on first run)
├── src/
│   ├── __init__.py            # Package initialization
│   ├── utils.py               # Database utilities, configuration
│   ├── extract.py             # Data extraction from Yahoo Finance
│   ├── transform.py           # Feature engineering
│   ├── regimes.py             # ML-based regime detection
│   └── risk.py                # Risk signal generation
├── app/
│   └── dashboard.py           # Streamlit dashboard
├── main.py                    # Main pipeline orchestrator
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Internet connection (for data download)

### Installation

1. **Clone or download this project**:
   ```bash
   cd copper_market_intelligence
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Pipeline

3. **Execute the main pipeline** (downloads data, runs analysis):
   ```bash
   python main.py
   ```

   This will:
   - Extract 5 years of copper futures and USD Index data
   - Compute financial indicators (volatility, momentum, MAs, forward slope)
   - Detect market regimes using machine learning
   - Generate risk signals
   - Store all results in DuckDB

   **Expected runtime**: 2-5 minutes (depending on internet speed)

   **Optional**: Skip data extraction and use existing data:
   ```bash
   python main.py --skip-extract
   ```

### Launching the Dashboard

4. **Start the Streamlit dashboard**:
   ```bash
   streamlit run app/dashboard.py
   ```

   The dashboard will open in your browser at `http://localhost:8501`

## 📱 Dashboard Features

### Tab 1: Market Regimes
- **Visualization**: Copper price chart with color-coded regime periods
- **Date Range Selector**: Focus on specific time periods
- **Regime Distribution**: Pie chart and statistics
- **Interactive**: Hover for detailed information

### Tab 2: Risk Signals
- **Risk Timeline**: Track risk levels over time
- **Current Status**: Latest risk assessment
- **Historical Distribution**: Days spent in each risk level
- **Recent Activity**: Last 10 days of risk levels

### Tab 3: Scenario Analysis
- **Interactive Simulation**: Adjust USD, volatility, and momentum
- **Impact Assessment**: See projected regime shifts
- **Action Recommendations**: Trading implications
- **Sensitivity Analysis**: Key market drivers

## 📈 Data Sources

- **Copper Futures (HG=F)**: COMEX copper futures from Yahoo Finance
- **USD Index (DX-Y.NYB)**: US Dollar Index from Yahoo Finance
- **Forward Curve**: Simulated from spot prices (in production, use actual futures contracts)

## 🔧 Module Descriptions

### `extract.py` - Data Engineering
- Downloads market data using `yfinance`
- Initializes DuckDB database schema
- Stores raw data in normalized tables
- Handles API errors and data validation

### `transform.py` - Feature Engineering
- Computes rolling volatility (annualized)
- Calculates momentum indicators (short and long-term)
- Generates moving averages (50-day and 200-day)
- Computes forward curve slope (contango/backwardation)
- Normalizes features using StandardScaler

### `regimes.py` - AI/ML
- Loads normalized features from database
- Applies Gaussian Mixture Model clustering
- Interprets clusters as economic regimes
- Stores regime labels with confidence scores
- Provides visualization functions

### `risk.py` - Risk Assessment
- Maps regimes to risk levels (Low/Medium/High)
- Generates risk scores (1-3)
- Identifies regime transitions
- Provides risk query functions
- Calculates aggregate risk metrics

### `main.py` - Pipeline Orchestration
- Runs complete end-to-end workflow
- Progress logging and error handling
- Command-line interface
- Status reporting

### `dashboard.py` - Visualization
- Interactive Streamlit application
- Real-time data from DuckDB
- Professional trading desk aesthetic
- Scenario analysis tools

## 🎓 Skills Demonstrated

### Data Engineering
- ETL pipeline design
- DuckDB for analytical workloads
- Data validation and quality checks
- Modular, reusable code architecture

### Financial Engineering
- Time series feature engineering
- Volatility and momentum calculations
- Technical indicators (MAs, forward curve)
- Risk metrics and signals

### Machine Learning
- Unsupervised learning (clustering)
- Feature normalization and preprocessing
- Model selection (KMeans vs. GMM)
- Probabilistic assignments
- Economic interpretation of ML results

### Software Engineering
- Clean code principles
- Separation of concerns
- Error handling and logging
- Documentation
- Command-line interfaces

### Data Visualization
- Interactive dashboards (Streamlit)
- Time series visualization (Plotly)
- Professional UI/UX design
- Real-time data updates

## 🔮 Future Enhancements

### Data
- [ ] Integrate LME copper stock levels (physical supply data)
- [ ] Add Chinese PMI and industrial production data
- [ ] Include actual futures contracts for forward curve (not simulated)
- [ ] Incorporate options data for implied volatility

### Features
- [ ] News sentiment analysis using NLP
- [ ] Social media sentiment tracking
- [ ] Correlation analysis with other commodities
- [ ] Seasonality detection

### ML/AI
- [ ] Regime transition prediction (supervised learning)
- [ ] Anomaly detection for unusual market behavior
- [ ] Ensemble methods for more robust regimes
- [ ] Feature importance analysis

### Dashboard
- [ ] Real-time data updates (WebSocket)
- [ ] Email/SMS alerts for regime changes
- [ ] Portfolio optimization tools
- [ ] Backtesting framework
- [ ] Export reports to PDF

### Deployment
- [ ] Docker containerization
- [ ] Cloud deployment (AWS/GCP/Azure)
- [ ] API endpoints for programmatic access
- [ ] Automated daily pipeline execution

## ⚠️ Disclaimer

This project is for **educational and demonstration purposes only**. It is not financial advice and should not be used for actual trading decisions without proper due diligence, risk management, and professional consultation.

Market conditions can change rapidly, and past patterns do not guarantee future results. Always conduct your own research and consult with qualified financial advisors before making investment decisions.

## 📚 References

- **Copper Market Fundamentals**: [LME Copper](https://www.lme.com/Metals/Non-ferrous/Copper)
- **Technical Analysis**: Murphy, J. (1999). *Technical Analysis of the Financial Markets*
- **Machine Learning**: Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*
- **Commodities Trading**: Till, H. (2006). *EDHEC Risk and Asset Management Research Centre*

## 📧 Contact

For questions, suggestions, or collaboration opportunities, please reach out or submit an issue.

---

**Built with**: Python, DuckDB, scikit-learn, Streamlit, Plotly, yfinance

**License**: MIT (for educational use)
