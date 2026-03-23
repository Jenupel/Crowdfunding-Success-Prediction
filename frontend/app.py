# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib style
plt.style.use('seaborn-v0_8')

# Set page configuration
st.set_page_config(
    page_title="Sri Lanka Crowdfunding Success Predictor",
    page_icon="💰",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e8b57;
        margin-bottom: 1rem;
    }
    .success {
        color: #2e8b57;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .failure {
        color: #ff4b4b;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">💰 Sri Lanka Crowdfunding Success Predictor</h1>', unsafe_allow_html=True)
st.markdown("""
This system predicts whether a crowdfunding campaign in Sri Lanka will succeed based on key campaign parameters.
Enter campaign details below to get a prediction.
""")

# Load model files
@st.cache_resource
def load_model_files():
    """Load the trained model, scaler, and feature names"""
    try:
        model = joblib.load("../model_files/crowdfunding_campaigns_model.pkl")
        scaler = joblib.load("../model_files/scaler.pkl")
        feature_names = joblib.load("../model_files/feature_names.pkl")
        
        return {
            'model': model,
            'scaler': scaler,
            'feature_names': feature_names,
            'loaded': True
        }
    except Exception as e:
        st.error(f"Error loading model files: {str(e)}")
        return {'loaded': False}

# Function to prepare sample for prediction
def prepare_sample_for_prediction(sample_dict, training_cols, scaler_obj):
    """Prepare sample data to match training format"""
    sample_df = pd.DataFrame([sample_dict])
    sample_encoded = pd.get_dummies(sample_df, drop_first=True)
    
    for col in training_cols:
        if col not in sample_encoded.columns:
            sample_encoded[col] = 0
    
    sample_encoded = sample_encoded[training_cols]
    sample_scaled = scaler_obj.transform(sample_encoded)
    
    return sample_scaled

# Function to check campaign success factors
def check_campaign_factors(sample):
    """Check which success factors are missing"""
    missing_factors = []
    
    # Check each success factor
    if sample['first_day_percentage'] < 15:
        missing_factors.append(f"First day percentage ({sample['first_day_percentage']}% < 15%)")
    
    if sample['has_video'] == 0:
        missing_factors.append("No video")
    
    if sample['organizer_verification'] == 0:
        missing_factors.append("Organizer not verified")
    
    if sample['images_count'] < 4:
        missing_factors.append(f"Images count ({sample['images_count']} < 4)")
    
    if sample['goal_amount_LKR'] > 800000:
        missing_factors.append(f"Goal amount (LKR {sample['goal_amount_LKR']:,} > 800,000)")
    
    if sample['updates_count'] < 3:
        missing_factors.append(f"Updates count ({sample['updates_count']} < 3)")
    
    if sample['first_week_backers'] < 50:
        missing_factors.append(f"First week backers ({sample['first_week_backers']} < 50)")
    
    if sample['shared_fb_groups'] < 5:
        missing_factors.append(f"Facebook groups ({sample['shared_fb_groups']} < 5)")
    
    return missing_factors

# Main app - Single Prediction Only
st.markdown('<h2 class="sub-header">📈 Single Campaign Analysis</h2>', unsafe_allow_html=True)

# Load model files
model_data = load_model_files()

if not model_data['loaded']:
    st.error("Please ensure model files are in the 'model_files' folder:")
    st.code("""
    model_files/
    ├── crowdfunding_campaigns_model.pkl
    ├── scaler.pkl
    └── feature_names.pkl
    """)
    st.stop()

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Campaign Information")
    category = st.selectbox(
        "Category",
        ["Medical", "Education", "Disaster", "Community", "Environmental"],
        index=0
    )
    
    goal_amount_LKR = st.number_input(
        "Goal Amount (LKR)",
        50000.0, 3000000.0, 600000.0, 50000.0
    )
    
    campaign_duration = st.slider(
        "Campaign Duration (Days)",
        10, 60, 30
    )
    
    description_length = st.slider(
        "Description Length (Words)",
        100, 800, 500
    )
    
    images_count = st.slider(
        "Number of Images",
        0, 10, 5
    )
    
    has_video = st.selectbox(
        "Has Video?",
        ["No", "Yes"],
        index=0
    )
    
    updates_count = st.slider(
        "Number of Updates",
        0, 10, 4
    )

with col2:
    st.markdown("### Campaign Performance")
    
    organizer_verification = st.selectbox(
        "Organizer Verified?",
        ["No", "Yes"],
        index=1
    )
    
    first_day_percentage = st.slider(
        "First Day Percentage (%)",
        0.0, 30.0, 15.0, 0.5
    )
    
    first_week_backers = st.slider(
        "First Week Backers",
        0, 200, 80
    )
    
    shared_fb_groups = st.slider(
        "Facebook Groups Shared",
        0, 15, 6
    )
    
    religious_connection = st.selectbox(
        "Religious Connection?",
        ["No", "Yes"],
        index=0
    )
    
    month_launched = st.selectbox(
        "Month Launched",
        ["January", "February", "March", "April", "May", "June",
         "July", "August", "September", "October", "November", "December"],
        index=4
    )
    
    urban_rural = st.selectbox(
        "Location Type",
        ["Urban", "Suburban", "Rural"],
        index=0
    )

# Quick success check
st.markdown("### ⚡ Quick Success Check")
sample_check = {
    'first_day_percentage': first_day_percentage,
    'has_video': 1 if has_video == "Yes" else 0,
    'organizer_verification': 1 if organizer_verification == "Yes" else 0,
    'images_count': images_count,
    'goal_amount_LKR': goal_amount_LKR,
    'updates_count': updates_count,
    'first_week_backers': first_week_backers,
    'shared_fb_groups': shared_fb_groups
}
missing_factors = check_campaign_factors(sample_check)

if missing_factors:
    st.warning(f"⚠️ **Missing success factors:** {', '.join(missing_factors[:3])}")
    if len(missing_factors) > 3:
        st.caption(f"And {len(missing_factors)-3} more factors...")
else:
    st.success("✅ All key success factors are met")

# Predict button
if st.button("🔍 Predict Campaign Success", type="primary", use_container_width=True):
    # Create sample dictionary
    sample = {
        'category': category,
        'goal_amount_LKR': goal_amount_LKR,
        'campaign_duration': campaign_duration,
        'description_length': description_length,
        'images_count': images_count,
        'has_video': 1 if has_video == "Yes" else 0,
        'updates_count': updates_count,
        'organizer_verification': 1 if organizer_verification == "Yes" else 0,
        'first_day_percentage': first_day_percentage,
        'first_week_backers': first_week_backers,
        'shared_fb_groups': shared_fb_groups,
        'religious_connection': 1 if religious_connection == "Yes" else 0,
        'month_launched': month_launched,
        'urban_rural': urban_rural
    }
    
    # Prepare and predict
    sample_scaled = prepare_sample_for_prediction(
        sample, 
        model_data['feature_names'], 
        model_data['scaler']
    )
    prediction = model_data['model'].predict(sample_scaled)[0]
    probability = model_data['model'].predict_proba(sample_scaled)[0]
    
    # Display results
    st.markdown("---")
    st.markdown("## 📊 Prediction Results")
    
    if prediction == 1:
        st.success("### ✅ CAMPAIGN LIKELY TO SUCCEED")
        st.markdown(f'<p class="success">Confidence: {probability[1]*100:.1f}%</p>', unsafe_allow_html=True)
    else:
        st.error("### ⚠️ CAMPAIGN LIKELY TO FAIL")
        st.markdown(f'<p class="failure">Confidence: {probability[0]*100:.1f}%</p>', unsafe_allow_html=True)
    
    # Show missing factors if any
    if missing_factors:
        st.warning(f"**Missing success factors:** {', '.join(missing_factors)}")
    
    # Show success thresholds
    st.markdown("### Success Thresholds")
    thresholds_df = pd.DataFrame({
        'Factor': ['First Day %', 'Has Video', 'Organizer Verified', 'Images Count', 
                  'Goal Amount', 'Updates Count', 'First Week Backers', 'FB Groups Shared'],
        'Success Threshold': ['≥15%', 'Yes', 'Yes', '≥4', 
                            '≤800,000 LKR', '≥3', '≥50', '≥5'],
        'Your Value': [f"{first_day_percentage}%", has_video, organizer_verification, 
                      f"{images_count}", f"LKR {goal_amount_LKR:,.0f}", 
                      f"{updates_count}", f"{first_week_backers}", f"{shared_fb_groups}"]
    })
    st.table(thresholds_df)