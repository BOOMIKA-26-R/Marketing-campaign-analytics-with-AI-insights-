import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans


@st.cache_data
def load_marketing_data():
    np.random.seed(42)

    data = {
        'Campaign_ID': [f'CPN_{i}' for i in range(1, 101)],
        'Spend': np.random.randint(1000, 5000, 100),
        'Clicks': np.random.randint(500, 2000, 100),
        'Conversions': np.random.randint(10, 100, 100),
    }
    df = pd.DataFrame(data)
    df['ROI'] = (df['Conversions'] * 50) / df['Spend'] # ROI Calculation
    
    X = df[['Spend', 'ROI']]
    kmeans = KMeans(n_clusters=3, n_init=10)
    df['AI_Segment'] = kmeans.fit_predict(X)
    
    seg_map = {0: "Budget Optimized", 1: "High Performer", 2: "Under-Performing"}
    df['Insight'] = df['AI_Segment'].map(seg_map)
    return df

st.set_page_config(page_title="Marketing AI", layout="wide")
st.title("📈 Marketing Campaign AI Dashboard")

df = load_marketing_data()

col1, col2, col3 = st.columns(3)
col1.metric("Total Spend", f"${df['Spend'].sum():,}")
col2.metric("Avg Conversion Rate", f"{round((df['Conversions'].sum()/df['Clicks'].sum())*100, 2)}%")
col3.metric("Best ROI", f"{df['ROI'].max():.2f}x")

st.markdown("---")

st.subheader("🤖 AI-Driven Campaign Insights")
selected_segment = st.selectbox("Filter by AI Insight:", df['Insight'].unique())

filtered_df = df[df['Insight'] == selected_segment]
st.write(f"Showing {len(filtered_df)} campaigns identified as **{selected_segment}**.")
st.dataframe(filtered_df[['Campaign_ID', 'Spend', 'Conversions', 'ROI', 'Insight']], use_container_width=True)

st.subheader("📊 Performance Cluster Map (Spend vs ROI)")
st.scatter_chart(df, x='Spend', y='ROI', color='Insight')

st.info("💡 **AI Tip:** Campaigns in the 'High Performer' group should receive increased budget allocation.")
