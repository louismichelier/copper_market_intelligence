"""
Streamlit Dashboard for Copper Market Intelligence Assistant

Interactive visualization and analysis tool for commodities traders:
- Tab 1: Market Regimes - Visualize copper prices with regime periods
- Tab 2: Risk Signals - Track risk levels over time
- Tab 3: Scenario Analysis - Simulate market scenarios

Economic Context:
This dashboard translates complex data into actionable insights for desk traders.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import get_db_connection
from src.risk import get_current_risk_level, calculate_risk_metrics

# Page configuration
st.set_page_config(
    page_title="Copper Market Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 5px;
    }
    h1 {
        color: #ff6b35;
        font-weight: 700;
    }
    h2 {
        color: #4ecdc4;
    }
    h3 {
        color: #95e1d3;
    }
    .risk-low {
        color: #00ff00;
        font-weight: bold;
    }
    .risk-medium {
        color: #ffaa00;
        font-weight: bold;
    }
    .risk-high {
        color: #ff0000;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data(ttl=300)  # Cache for 5 minutes
def load_market_data():
    """Load copper prices and regimes from database."""
    with get_db_connection() as conn:
        query = """
            SELECT 
                f.date,
                f.close,
                f.volatility,
                f.momentum_short,
                r.regime_name,
                rs.risk_level
            FROM features f
            LEFT JOIN regimes r ON f.date = r.date
            LEFT JOIN risk_signals rs ON f.date = rs.date
            ORDER BY f.date
        """
        df = conn.execute(query).df()
    return df


@st.cache_data(ttl=300)
def load_risk_data():
    """Load risk signals from database."""
    with get_db_connection() as conn:
        query = """
            SELECT 
                date,
                risk_level,
                risk_score,
                regime_name
            FROM risk_signals
            ORDER BY date
        """
        df = conn.execute(query).df()
    return df


def display_header():
    """Display dashboard header with current status."""
    st.title("📊 Copper Market Intelligence Assistant")
    st.markdown("### Professional Commodities Desk Analytics")
    
    # Current market status
    current = get_current_risk_level()
    metrics = calculate_risk_metrics()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Current Regime",
            current.get('regime_name', 'N/A'),
            help="Current market regime based on ML clustering"
        )
    
    with col2:
        risk_level = current.get('risk_level', 'N/A')
        risk_class = f"risk-{risk_level.lower()}" if risk_level != 'N/A' else ""
        st.metric(
            "Risk Level",
            risk_level,
            help="Current risk assessment: Low/Medium/High"
        )
    
    with col3:
        st.metric(
            "Avg Risk Score",
            f"{metrics.get('average_risk_score', 0):.2f}/3",
            help="Historical average risk score"
        )
    
    with col4:
        st.metric(
            "30-Day Avg Risk",
            f"{metrics.get('recent_30d_avg_risk', 0):.2f}/3",
            help="Recent 30-day average risk score"
        )
    
    st.markdown("---")


def tab_market_regimes():
    """Tab 1: Market Regimes Visualization."""
    st.header("Market Regimes Over Time")
    st.markdown("""
    This chart shows copper prices color-coded by market regime:
    - **🟢 Expansion**: Low volatility, positive momentum, stable growth
    - **🟡 Transition**: Mixed signals, moderate volatility, uncertainty
    - **🔴 Stress**: High volatility, negative momentum, risk-off
    """)
    
    # Load data
    df = load_market_data()
    
    if df.empty:
        st.warning("No data available. Please run the main pipeline first: `python main.py`")
        return
    
    # Date range selector
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input(
            "Start Date",
            value=df['date'].min(),
            min_value=df['date'].min(),
            max_value=df['date'].max()
        )
    with col2:
        end_date = st.date_input(
            "End Date",
            value=df['date'].max(),
            min_value=df['date'].min(),
            max_value=df['date'].max()
        )
    
    # Filter data
    mask = (df['date'] >= pd.Timestamp(start_date)) & (df['date'] <= pd.Timestamp(end_date))
    df_filtered = df[mask]
    
    # Create plot
    fig = go.Figure()
    
    # Define regime colors
    regime_colors = {
        'Expansion': '#00ff00',
        'Transition': '#ffaa00',
        'Stress': '#ff0000'
    }
    
    # Plot copper price
    fig.add_trace(go.Scatter(
        x=df_filtered['date'],
        y=df_filtered['close'],
        mode='lines',
        name='Copper Price',
        line=dict(color='#4ecdc4', width=2),
        hovertemplate='<b>Date</b>: %{x}<br><b>Price</b>: $%{y:.2f}<extra></extra>'
    ))
    
    # Add regime background colors
    for regime in regime_colors.keys():
        regime_data = df_filtered[df_filtered['regime_name'] == regime]
        if not regime_data.empty:
            fig.add_trace(go.Scatter(
                x=regime_data['date'],
                y=regime_data['close'],
                mode='markers',
                name=regime,
                marker=dict(
                    color=regime_colors[regime],
                    size=8,
                    opacity=0.6
                ),
                hovertemplate=f'<b>{regime}</b><br>Date: %{{x}}<br>Price: $%{{y:.2f}}<extra></extra>'
            ))
    
    fig.update_layout(
        title="Copper Futures Price with Market Regimes",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        hovermode='x unified',
        template='plotly_dark',
        height=600,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Regime statistics
    st.subheader("Regime Distribution")
    col1, col2 = st.columns(2)
    
    with col1:
        regime_counts = df_filtered['regime_name'].value_counts()
        fig_pie = px.pie(
            values=regime_counts.values,
            names=regime_counts.index,
            title="Regime Distribution",
            color=regime_counts.index,
            color_discrete_map=regime_colors
        )
        fig_pie.update_layout(template='plotly_dark')
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        st.markdown("### Regime Statistics")
        for regime in ['Expansion', 'Transition', 'Stress']:
            count = regime_counts.get(regime, 0)
            pct = (count / len(df_filtered) * 100) if len(df_filtered) > 0 else 0
            st.metric(regime, f"{count} days ({pct:.1f}%)")


def tab_risk_signals():
    """Tab 2: Risk Signals Visualization."""
    st.header("Risk Signals Over Time")
    st.markdown("""
    Track risk levels to inform position sizing and hedging decisions:
    - **Low Risk**: Favorable for larger positions, lower hedging
    - **Medium Risk**: Reduce position size, monitor closely
    - **High Risk**: Defensive positioning, increase hedging
    """)
    
    # Load data
    df = load_risk_data()
    
    if df.empty:
        st.warning("No risk data available. Please run the main pipeline first: `python main.py`")
        return
    
    # Risk level timeline
    fig = go.Figure()
    
    risk_colors = {
        'Low': '#00ff00',
        'Medium': '#ffaa00',
        'High': '#ff0000'
    }
    
    for risk_level in ['Low', 'Medium', 'High']:
        risk_data = df[df['risk_level'] == risk_level]
        if not risk_data.empty:
            fig.add_trace(go.Scatter(
                x=risk_data['date'],
                y=risk_data['risk_score'],
                mode='markers',
                name=risk_level,
                marker=dict(
                    color=risk_colors[risk_level],
                    size=10,
                    opacity=0.7
                ),
                hovertemplate=f'<b>{risk_level} Risk</b><br>Date: %{{x}}<br>Score: %{{y}}<extra></extra>'
            ))
    
    # Add trend line
    fig.add_trace(go.Scatter(
        x=df['date'],
        y=df['risk_score'],
        mode='lines',
        name='Risk Trend',
        line=dict(color='#4ecdc4', width=1, dash='dash'),
        opacity=0.5
    ))
    
    fig.update_layout(
        title="Risk Level Timeline",
        xaxis_title="Date",
        yaxis_title="Risk Score (1=Low, 2=Medium, 3=High)",
        yaxis=dict(tickmode='linear', tick0=1, dtick=1),
        hovermode='x unified',
        template='plotly_dark',
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Risk statistics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Risk Distribution")
        risk_counts = df['risk_level'].value_counts()
        for risk_level in ['Low', 'Medium', 'High']:
            count = risk_counts.get(risk_level, 0)
            pct = (count / len(df) * 100) if len(df) > 0 else 0
            st.metric(f"{risk_level} Risk Days", f"{count} ({pct:.1f}%)")
    
    with col2:
        st.subheader("Recent Risk Levels (Last 10 Days)")
        recent = df.tail(10)[['date', 'risk_level', 'regime_name']].sort_values('date', ascending=False)
        st.dataframe(recent, use_container_width=True, hide_index=True)


def tab_scenario_analysis():
    """Tab 3: Scenario Analysis."""
    st.header("Scenario Analysis")
    st.markdown("""
    Simulate market scenarios to assess potential impact on risk levels.
    Adjust key market drivers to see how regimes might shift.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Scenario Inputs")
        
        usd_change = st.slider(
            "USD Index Change (%)",
            min_value=-20.0,
            max_value=20.0,
            value=0.0,
            step=0.5,
            help="Simulate USD strength change. Negative = weaker dollar (bullish for copper)"
        )
        
        volatility_change = st.slider(
            "Volatility Change (%)",
            min_value=-50.0,
            max_value=100.0,
            value=0.0,
            step=5.0,
            help="Simulate volatility change. Positive = higher uncertainty"
        )
        
        momentum_change = st.slider(
            "Momentum Change (%)",
            min_value=-20.0,
            max_value=20.0,
            value=0.0,
            step=1.0,
            help="Simulate momentum change. Positive = stronger uptrend"
        )
    
    with col2:
        st.subheader("Scenario Impact Assessment")
        
        # Load current data
        current = get_current_risk_level()
        current_regime = current.get('regime_name', 'Unknown')
        current_risk = current.get('risk_level', 'Unknown')
        
        st.markdown(f"**Current State:**")
        st.markdown(f"- Regime: {current_regime}")
        st.markdown(f"- Risk Level: {current_risk}")
        
        st.markdown("---")
        
        # Simple scenario logic
        st.markdown(f"**Scenario Projection:**")
        
        # Determine projected regime based on scenario
        projected_regime = current_regime
        projected_risk = current_risk
        
        # Logic for scenario impact
        stress_factors = 0
        expansion_factors = 0
        
        if volatility_change > 20:
            stress_factors += 1
        elif volatility_change < -10:
            expansion_factors += 1
        
        if usd_change > 5:
            stress_factors += 1  # Strong dollar = bearish for copper
        elif usd_change < -5:
            expansion_factors += 1  # Weak dollar = bullish for copper
        
        if momentum_change < -5:
            stress_factors += 1
        elif momentum_change > 5:
            expansion_factors += 1
        
        # Determine projected regime
        if stress_factors >= 2:
            projected_regime = "Stress"
            projected_risk = "High"
        elif expansion_factors >= 2:
            projected_regime = "Expansion"
            projected_risk = "Low"
        else:
            projected_regime = "Transition"
            projected_risk = "Medium"
        
        st.markdown(f"- Projected Regime: **{projected_regime}**")
        st.markdown(f"- Projected Risk: **{projected_risk}**")
        
        # Impact summary
        st.markdown("---")
        st.markdown("**Impact Summary:**")
        
        if projected_regime != current_regime:
            st.warning(f"⚠️ Regime shift expected: {current_regime} → {projected_regime}")
            
            if projected_risk == "High":
                st.error("🔴 **Action**: Reduce exposure, increase hedging")
            elif projected_risk == "Low":
                st.success("🟢 **Action**: Favorable conditions for long positions")
            else:
                st.info("🟡 **Action**: Monitor closely, adjust position sizing")
        else:
            st.info("✓ No significant regime shift expected under this scenario")
        
        # Sensitivity notes
        st.markdown("---")
        st.markdown("**Key Sensitivities:**")
        st.markdown(f"- USD Impact: {'Bearish' if usd_change > 0 else 'Bullish' if usd_change < 0 else 'Neutral'}")
        st.markdown(f"- Volatility: {'Elevated' if volatility_change > 0 else 'Reduced' if volatility_change < 0 else 'Stable'}")
        st.markdown(f"- Momentum: {'Strengthening' if momentum_change > 0 else 'Weakening' if momentum_change < 0 else 'Stable'}")


def main():
    """Main dashboard application."""
    display_header()
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs([
        "📈 Market Regimes",
        "⚠️ Risk Signals",
        "🎯 Scenario Analysis"
    ])
    
    with tab1:
        tab_market_regimes()
    
    with tab2:
        tab_risk_signals()
    
    with tab3:
        tab_scenario_analysis()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Copper Market Intelligence Assistant | Built with Streamlit, DuckDB, and scikit-learn</p>
        <p>⚠️ For educational and demonstration purposes only. Not financial advice.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
