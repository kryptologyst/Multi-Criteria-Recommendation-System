"""
Interactive Streamlit demo for multi-criteria recommendation system.

This demo allows users to:
1. Select a user and see their preferences
2. Get personalized recommendations
3. Explore item similarities
4. Visualize criteria distributions
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data import MultiCriteriaDataset
from src.models.multi_criteria import (
    WeightedSumRecommender,
    TOPSISRecommender,
    VIKORRecommender,
    UtilityBasedRecommender
)
from src.utils.data_generation import generate_synthetic_data


@st.cache_data
def load_or_generate_data():
    """Load or generate synthetic data for the demo."""
    try:
        # Try to load existing data
        items_df = pd.read_csv("data/items.csv")
        interactions_df = pd.read_csv("data/interactions.csv")
        users_df = pd.read_csv("data/users.csv")
        return MultiCriteriaDataset(items_df, interactions_df, users_df)
    except FileNotFoundError:
        # Generate new data if files don't exist
        st.info("No existing data found. Generating synthetic data...")
        items_df, interactions_df, users_df = generate_synthetic_data(
            n_users=500, n_items=200, n_interactions=5000
        )
        return MultiCriteriaDataset(items_df, interactions_df, users_df)


def create_criteria_radar_chart(user_weights: dict, item_features: dict, title: str):
    """Create a radar chart for criteria comparison."""
    criteria = list(user_weights.keys())
    
    fig = go.Figure()
    
    # Add user weights
    fig.add_trace(go.Scatterpolar(
        r=list(user_weights.values()),
        theta=criteria,
        fill='toself',
        name='User Weights',
        line_color='blue'
    ))
    
    # Add item features (normalized)
    normalized_features = [item_features.get(c, 0) / 5.0 for c in criteria]
    fig.add_trace(go.Scatterpolar(
        r=normalized_features,
        theta=criteria,
        fill='toself',
        name='Item Features',
        line_color='red'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title=title
    )
    
    return fig


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Multi-Criteria Recommendation System",
        page_icon="🎯",
        layout="wide"
    )
    
    st.title("🎯 Multi-Criteria Recommendation System")
    st.markdown("Explore personalized recommendations based on multiple criteria")
    
    # Load data
    dataset = load_or_generate_data()
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Model selection
    model_name = st.sidebar.selectbox(
        "Select Recommendation Model",
        ["WeightedSum", "TOPSIS", "VIKOR", "UtilityBased"]
    )
    
    # User selection
    user_ids = dataset.interactions_df['user_id'].unique()
    selected_user = st.sidebar.selectbox("Select User", user_ids)
    
    # Number of recommendations
    top_k = st.sidebar.slider("Number of Recommendations", 5, 20, 10)
    
    # Main content
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("User Profile")
        
        # Get user weights
        user_weights = dataset.get_user_weights(selected_user)
        if user_weights:
            st.subheader("Criteria Weights")
            for criterion, weight in user_weights.items():
                st.metric(criterion.title(), f"{weight:.3f}")
            
            # User weights visualization
            fig_weights = px.bar(
                x=list(user_weights.keys()),
                y=list(user_weights.values()),
                title="User Criteria Weights",
                labels={'x': 'Criteria', 'y': 'Weight'}
            )
            st.plotly_chart(fig_weights, use_container_width=True)
        else:
            st.info("No user weights available. Using equal weights.")
            criteria_names = dataset.get_criteria_names()
            user_weights = {c: 1.0/len(criteria_names) for c in criteria_names}
    
    with col2:
        st.header("Recommendations")
        
        # Initialize and train model
        if model_name == "WeightedSum":
            model = WeightedSumRecommender()
        elif model_name == "TOPSIS":
            model = TOPSISRecommender()
        elif model_name == "VIKOR":
            model = VIKORRecommender()
        elif model_name == "UtilityBased":
            model = UtilityBasedRecommender()
        
        model.fit(dataset)
        
        # Generate recommendations
        try:
            recommendations = model.recommend(
                user_id=selected_user,
                dataset=dataset,
                top_k=top_k,
                exclude_seen=True
            )
            
            if recommendations:
                st.subheader(f"Top {len(recommendations)} Recommendations")
                
                # Display recommendations
                for i, rec in enumerate(recommendations, 1):
                    with st.expander(f"{i}. {rec.item_id} (Score: {rec.score:.3f})"):
                        st.write(f"**Explanation:** {rec.explanation}")
                        
                        if rec.criteria_scores:
                            st.write("**Criteria Breakdown:**")
                            criteria_df = pd.DataFrame([
                                {"Criteria": k, "Score": v}
                                for k, v in rec.criteria_scores.items()
                            ])
                            st.dataframe(criteria_df, use_container_width=True)
                            
                            # Get item features for radar chart
                            item_features = dataset.get_item_features(rec.item_id)
                            radar_fig = create_criteria_radar_chart(
                                user_weights, item_features, f"{rec.item_id} Features"
                            )
                            st.plotly_chart(radar_fig, use_container_width=True)
            else:
                st.warning("No recommendations available for this user.")
                
        except Exception as e:
            st.error(f"Error generating recommendations: {e}")
    
    # Dataset statistics
    st.header("Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Users", dataset.interactions_df['user_id'].nunique())
    
    with col2:
        st.metric("Items", dataset.items_df['item_id'].nunique())
    
    with col3:
        st.metric("Interactions", len(dataset.interactions_df))
    
    with col4:
        sparsity = 1 - (len(dataset.interactions_df) / 
                        (dataset.interactions_df['user_id'].nunique() * 
                         dataset.items_df['item_id'].nunique()))
        st.metric("Sparsity", f"{sparsity:.3f}")
    
    # Criteria distribution
    st.subheader("Criteria Distribution")
    criteria_names = dataset.get_criteria_names()
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=criteria_names,
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    for i, criterion in enumerate(criteria_names):
        row = i // 2 + 1
        col = i % 2 + 1
        
        fig.add_trace(
            go.Histogram(
                x=dataset.items_df[criterion],
                name=criterion,
                nbinsx=20
            ),
            row=row, col=col
        )
    
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Item similarity search
    st.header("Item Similarity Search")
    
    # Item selection
    item_ids = dataset.items_df['item_id'].tolist()
    selected_item = st.selectbox("Select Item for Similarity Search", item_ids)
    
    if selected_item:
        # Find similar items based on criteria
        item_features = dataset.get_item_features(selected_item)
        
        similarities = []
        for item_id in item_ids:
            if item_id != selected_item:
                other_features = dataset.get_item_features(item_id)
                
                # Calculate cosine similarity
                vec1 = np.array(list(item_features.values()))
                vec2 = np.array(list(other_features.values()))
                
                similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                similarities.append((item_id, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        st.subheader(f"Items Similar to {selected_item}")
        
        # Display top 5 similar items
        for i, (item_id, similarity) in enumerate(similarities[:5], 1):
            st.write(f"{i}. {item_id} (Similarity: {similarity:.3f})")


if __name__ == "__main__":
    main()
