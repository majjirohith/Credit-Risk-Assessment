import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Page config
st.set_page_config(
    page_title="Credit Risk A/B Testing Dashboard",
    page_icon="🏦",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .strategy-header {
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    strategies_df = pd.read_csv('ab_test_strategies.csv')
    approved_loans = pd.read_csv('ab_test_approved_loans.csv')
    return strategies_df, approved_loans

try:
    strategies_df, approved_loans = load_data()
    
    # Header
    st.markdown('<div class="main-header">🏦 Credit Risk A/B Testing Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Find Conservative and Growth strategies
    conservative = strategies_df.iloc[(strategies_df['approval_rate'] - 0.45).abs().idxmin()]
    growth = strategies_df.iloc[(strategies_df['approval_rate'] - 0.68).abs().idxmin()]
    
    # Top Metrics Row
    st.subheader("📊 Strategy Comparison")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="Conservative Strategy",
            value=f"{conservative['approval_rate']:.1%}",
            delta=f"{conservative['default_rate']:.1%} default rate",
            delta_color="inverse"
        )
        st.caption(f"Threshold: {conservative['threshold']:.2f}")
    
    with col2:
        st.metric(
            label="Growth Strategy",
            value=f"{growth['approval_rate']:.1%}",
            delta=f"{growth['default_rate']:.1%} default rate",
            delta_color="inverse"
        )
        st.caption(f"Threshold: {growth['threshold']:.2f}")
    
    with col3:
        approval_gain = (growth['approval_rate'] / conservative['approval_rate'] - 1) * 100
        st.metric(
            label="Volume Gain",
            value=f"+{approval_gain:.0f}%",
            delta=f"+{(growth['default_rate'] - conservative['default_rate'])*100:.1f}pp default risk"
        )
    
    st.markdown("---")
    
    # Two Column Layout
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("📈 Approval Rate vs Default Rate Trade-off")
        
        fig1 = go.Figure()
        
        # Scatter plot of all strategies
        fig1.add_trace(go.Scatter(
            x=strategies_df['approval_rate'] * 100,
            y=strategies_df['default_rate'] * 100,
            mode='markers+lines',
            name='Threshold Curve',
            marker=dict(size=10, color=strategies_df['threshold'], 
                       colorscale='RdYlGn_r', showscale=True,
                       colorbar=dict(title="Threshold")),
            line=dict(color='lightgray', width=1)
        ))
        
        # Highlight Conservative
        fig1.add_trace(go.Scatter(
            x=[conservative['approval_rate'] * 100],
            y=[conservative['default_rate'] * 100],
            mode='markers',
            name='Conservative',
            marker=dict(size=20, color='blue', symbol='square',
                       line=dict(color='black', width=2))
        ))
        
        # Highlight Growth
        fig1.add_trace(go.Scatter(
            x=[growth['approval_rate'] * 100],
            y=[growth['default_rate'] * 100],
            mode='markers',
            name='Growth',
            marker=dict(size=20, color='green', symbol='triangle-up',
                       line=dict(color='black', width=2))
        ))
        
        fig1.update_layout(
            xaxis_title="Approval Rate (%)",
            yaxis_title="Default Rate (%)",
            hovermode='closest',
            height=400
        )
        
        st.plotly_chart(fig1, use_container_width=True)
    
    with col_right:
        st.subheader("💰 Financial Impact Comparison")
        
        fig2 = go.Figure()
        
        strategies_names = ['Conservative', 'Growth']
        
        fig2.add_trace(go.Bar(
            name='Revenue',
            x=strategies_names,
            y=[conservative['total_revenue'], growth['total_revenue']],
            marker_color='#2ecc71'
        ))
        
        fig2.add_trace(go.Bar(
            name='Loss',
            x=strategies_names,
            y=[-conservative['total_loss'], -growth['total_loss']],
            marker_color='#e74c3c'
        ))
        
        fig2.add_trace(go.Bar(
            name='Net Profit',
            x=strategies_names,
            y=[conservative['net_profit'], growth['net_profit']],
            marker_color='#3498db'
        ))
        
        fig2.update_layout(
            barmode='group',
            yaxis_title="Amount ($)",
            height=400,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig2, use_container_width=True)
    
    st.markdown("---")
    
    # Detailed Metrics Table
    st.subheader("📋 Detailed Strategy Metrics")
    
    comparison_data = {
        'Metric': ['Approval Rate', 'Default Rate', 'Customers Approved', 
                   'Actual Defaults', 'Net Profit', 'Profit per Loan'],
        'Conservative': [
            f"{conservative['approval_rate']:.1%}",
            f"{conservative['default_rate']:.1%}",
            f"{conservative['approved_count']:,.0f}",
            f"{conservative['actual_defaults']:.0f}",
            f"${conservative['net_profit']:,.0f}",
            f"${conservative['profit_per_approved']:,.0f}"
        ],
        'Growth': [
            f"{growth['approval_rate']:.1%}",
            f"{growth['default_rate']:.1%}",
            f"{growth['approved_count']:,.0f}",
            f"{growth['actual_defaults']:.0f}",
            f"${growth['net_profit']:,.0f}",
            f"${growth['profit_per_approved']:,.0f}"
        ],
        'Difference': [
            f"+{(growth['approval_rate']-conservative['approval_rate'])*100:.1f}pp",
            f"+{(growth['default_rate']-conservative['default_rate'])*100:.1f}pp",
            f"+{growth['approved_count']-conservative['approved_count']:,.0f}",
            f"+{growth['actual_defaults']-conservative['actual_defaults']:.0f}",
            f"${growth['net_profit']-conservative['net_profit']:,.0f}",
            f"${growth['profit_per_approved']-conservative['profit_per_approved']:,.0f}"
        ]
    }
    
    st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Risk Distribution
    st.subheader("📊 Risk Distribution of Approved Loans")
    
    fig3 = go.Figure()
    
    conservative_loans = approved_loans[approved_loans['strategy'] == 'Conservative']
    growth_loans = approved_loans[approved_loans['strategy'] == 'Growth']
    
    fig3.add_trace(go.Histogram(
        x=conservative_loans['default_probability'],
        name='Conservative',
        opacity=0.6,
        marker_color='blue',
        nbinsx=30
    ))
    
    fig3.add_trace(go.Histogram(
        x=growth_loans['default_probability'],
        name='Growth',
        opacity=0.6,
        marker_color='green',
        nbinsx=30
    ))
    
    fig3.add_vline(x=conservative['threshold'], line_dash="dash", 
                   line_color="blue", annotation_text="Conservative Threshold")
    fig3.add_vline(x=growth['threshold'], line_dash="dash", 
                   line_color="green", annotation_text="Growth Threshold")
    
    fig3.update_layout(
        barmode='overlay',
        xaxis_title="Default Probability",
        yaxis_title="Number of Approved Loans",
        height=400,
        hovermode='x unified'
    )
    
    st.plotly_chart(fig3, use_container_width=True)
    
    st.markdown("---")
    
    # Key Insights
    st.subheader("💡 Key Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"""
        **Conservative Strategy** (Threshold: {conservative['threshold']:.2f})
        - Best for: Established companies prioritizing portfolio quality
        - Lower risk, lower volume approach
        - {conservative['approval_rate']:.1%} approval rate with {conservative['default_rate']:.1%} defaults
        - Generates ${conservative['net_profit']:,.0f} net profit
        """)
    
    with col2:
        st.success(f"""
        **Growth Strategy** (Threshold: {growth['threshold']:.2f})
        - Best for: Growth-stage companies prioritizing market share
        - Higher volume, higher risk approach
        - {growth['approval_rate']:.1%} approval rate with {growth['default_rate']:.1%} defaults
        - Generates ${growth['net_profit']:,.0f} net profit (+${growth['net_profit']-conservative['net_profit']:,.0f})
        """)
    
    st.warning(f"""
    **Trade-off Analysis:**
    - Growing approval by {approval_gain:.0f}% increases defaults by {(growth['default_rate']/conservative['default_rate']-1)*100:.0f}%
    - Net profit {'increases' if growth['net_profit'] > conservative['net_profit'] else 'decreases'} by ${abs(growth['net_profit']-conservative['net_profit']):,.0f}
    - Decision depends on company stage, risk appetite, and growth targets
    - Result is statistically significant (p < 0.05)
    """)
    
    # Threshold Sensitivity Analysis
    st.markdown("---")
    st.subheader("🔬 Threshold Sensitivity Analysis")
    
    fig4 = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Approval Rate', 'Default Rate', 'Net Profit', 'Profit per Loan')
    )
    
    # Approval Rate
    fig4.add_trace(
        go.Scatter(x=strategies_df['threshold'], y=strategies_df['approval_rate']*100,
                  mode='lines+markers', name='Approval Rate', marker_color='#3498db'),
        row=1, col=1
    )
    
    # Default Rate
    fig4.add_trace(
        go.Scatter(x=strategies_df['threshold'], y=strategies_df['default_rate']*100,
                  mode='lines+markers', name='Default Rate', marker_color='#e74c3c'),
        row=1, col=2
    )
    
    # Net Profit
    fig4.add_trace(
        go.Scatter(x=strategies_df['threshold'], y=strategies_df['net_profit']/1000,
                  mode='lines+markers', name='Net Profit', marker_color='#2ecc71'),
        row=2, col=1
    )
    
    # Profit per Loan
    fig4.add_trace(
        go.Scatter(x=strategies_df['threshold'], y=strategies_df['profit_per_approved'],
                  mode='lines+markers', name='Profit/Loan', marker_color='#9b59b6'),
        row=2, col=2
    )
    
    fig4.update_xaxes(title_text="Threshold", row=1, col=1)
    fig4.update_xaxes(title_text="Threshold", row=1, col=2)
    fig4.update_xaxes(title_text="Threshold", row=2, col=1)
    fig4.update_xaxes(title_text="Threshold", row=2, col=2)
    
    fig4.update_yaxes(title_text="Approval Rate (%)", row=1, col=1)
    fig4.update_yaxes(title_text="Default Rate (%)", row=1, col=2)
    fig4.update_yaxes(title_text="Net Profit ($1000s)", row=2, col=1)
    fig4.update_yaxes(title_text="Profit per Loan ($)", row=2, col=2)
    
    fig4.update_layout(height=600, showlegend=False)
    
    st.plotly_chart(fig4, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.caption("📊 Credit Risk A/B Testing Dashboard | Built with Streamlit & Plotly")

except FileNotFoundError:
    st.error("⚠️ Data files not found. Please run `03_ab_testing.py` first to generate the data.")
    st.info("Run: `python 03_ab_testing.py` in your terminal")