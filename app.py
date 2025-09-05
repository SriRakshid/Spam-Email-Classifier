"""
Spam Email Classifier - Streamlit Web App
=========================================

A professional web application for spam email classification using machine learning.
Users can input email text and get real-time predictions with confidence scores.

Author: AI Assistant
Date: 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import io
import base64

# Page configuration
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .spam-prediction {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #f44336;
        margin: 1rem 0;
    }
    .ham-prediction {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
        margin: 1rem 0;
    }
    .stButton > button {
        background-color: #1f77b4;
        color: white;
        border-radius: 0.5rem;
        border: none;
        padding: 0.5rem 2rem;
        font-size: 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #1565c0;
    }
</style>
""", unsafe_allow_html=True)

# Download required NLTK data
@st.cache_data
def download_nltk_data():
    """Download required NLTK data"""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')

download_nltk_data()

class SpamClassifierApp:
    """Main application class for the spam classifier"""
    
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.model_name = None
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def load_model(self):
        """Load the pre-trained model"""
        try:
            with open('results/spam_classifier.pkl', 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            self.model_name = model_data['model_name']
            return True
        except FileNotFoundError:
            return False
    
    def preprocess_text(self, text):
        """Preprocess text for classification"""
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and stem
        tokens = [self.stemmer.stem(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        
        return ' '.join(tokens)
    
    def predict(self, text):
        """Predict if text is spam or ham"""
        if not self.model or not self.vectorizer:
            return None, None
        
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        # Vectorize
        text_vec = self.vectorizer.transform([processed_text])
        
        # Predict
        prediction = self.model.predict(text_vec)[0]
        probability = self.model.predict_proba(text_vec)[0]
        
        return prediction, probability

def create_word_cloud(text, title):
    """Create a word cloud visualization"""
    if not text:
        return None
    
    wordcloud = WordCloud(
        width=400, 
        height=300, 
        background_color='white',
        colormap='viridis'
    ).generate(text)
    
    fig = px.imshow(wordcloud.to_array())
    fig.update_layout(
        title=title,
        xaxis=dict(showticklabels=False),
        yaxis=dict(showticklabels=False)
    )
    
    return fig

def main():
    """Main application function"""
    
    # Initialize app
    app = SpamClassifierApp()
    
    # Header
    st.markdown('<h1 class="main-header">📧 Spam Email Classifier</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <p style="font-size: 1.2rem; color: #666;">
            A professional machine learning application to classify emails as spam or legitimate (ham)
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    model_loaded = app.load_model()
    
    if not model_loaded:
        st.error("⚠️ Model not found! Please train the model first by running the Jupyter notebook.")
        st.info("💡 Run the notebook in the `notebooks/` folder to train and save the model.")
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 🎛️ Model Information")
        st.markdown(f"""
        <div class="metric-card">
            <strong>Model:</strong> {app.model_name}<br>
            <strong>Status:</strong> ✅ Loaded<br>
            <strong>Features:</strong> {app.vectorizer.max_features if hasattr(app.vectorizer, 'max_features') else 'N/A'}
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("## 📊 Quick Stats")
        
        # Load sample data for stats
        try:
            df = pd.read_csv('data/sample_emails.csv')
            spam_count = len(df[df['label'] == 'spam'])
            ham_count = len(df[df['label'] == 'ham'])
            total_count = len(df)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Spam Emails", spam_count)
            with col2:
                st.metric("Ham Emails", ham_count)
            
            # Pie chart
            fig = px.pie(
                values=[spam_count, ham_count], 
                names=['Spam', 'Ham'],
                title="Dataset Distribution",
                color_discrete_map={'Spam': '#ff6b6b', 'Ham': '#4ecdc4'}
            )
            st.plotly_chart(fig, use_container_width=True)
            
        except FileNotFoundError:
            st.warning("Sample data not found")
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Classify Email", "📈 Analytics", "📚 Sample Data", "ℹ️ About"])
    
    with tab1:
        st.markdown('<h2 class="sub-header">Email Classification</h2>', unsafe_allow_html=True)
        
        # Input section
        col1, col2 = st.columns([2, 1])
        
        with col1:
            email_text = st.text_area(
                "Enter email text to classify:",
                height=200,
                placeholder="Paste your email content here...",
                help="Enter the subject and body of the email you want to classify"
            )
        
        with col2:
            st.markdown("### 📝 Tips for Better Results")
            st.markdown("""
            - Include both subject and body
            - Use complete sentences
            - Avoid very short text
            - Include context when possible
            """)
        
        # Classification button
        if st.button("🔍 Classify Email", type="primary"):
            if email_text.strip():
                with st.spinner("Analyzing email..."):
                    prediction, probability = app.predict(email_text)
                    
                    if prediction is not None:
                        # Display results
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            if prediction == 1:  # Spam
                                st.markdown(f"""
                                <div class="spam-prediction">
                                    <h3>🚨 SPAM DETECTED</h3>
                                    <p><strong>Confidence:</strong> {max(probability):.1%}</p>
                                    <p>This email appears to be spam based on its content and characteristics.</p>
                                </div>
                                """, unsafe_allow_html=True)
                            else:  # Ham
                                st.markdown(f"""
                                <div class="ham-prediction">
                                    <h3>✅ LEGITIMATE EMAIL</h3>
                                    <p><strong>Confidence:</strong> {max(probability):.1%}</p>
                                    <p>This email appears to be legitimate and safe.</p>
                                </div>
                                """, unsafe_allow_html=True)
                        
                        with col2:
                            # Probability chart
                            labels = ['Legitimate (Ham)', 'Spam']
                            values = probability
                            colors = ['#4caf50', '#f44336']
                            
                            fig = go.Figure(data=[go.Bar(
                                x=labels,
                                y=values,
                                marker_color=colors,
                                text=[f'{p:.1%}' for p in values],
                                textposition='auto'
                            )])
                            
                            fig.update_layout(
                                title="Classification Probabilities",
                                yaxis_title="Probability",
                                yaxis=dict(range=[0, 1]),
                                height=300
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Show processed text
                        with st.expander("🔍 See processed text"):
                            processed = app.preprocess_text(email_text)
                            st.text(processed)
                    else:
                        st.error("Error in classification. Please try again.")
            else:
                st.warning("Please enter some text to classify.")
    
    with tab2:
        st.markdown('<h2 class="sub-header">Analytics Dashboard</h2>', unsafe_allow_html=True)
        
        try:
            df = pd.read_csv('data/sample_emails.csv')
            
            # Text length analysis
            df['text_length'] = (df['subject'] + ' ' + df['body']).str.len()
            df['word_count'] = (df['subject'] + ' ' + df['body']).str.split().str.len()
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Text length distribution
                fig = px.box(
                    df, 
                    x='label', 
                    y='text_length',
                    title="Text Length Distribution",
                    color='label',
                    color_discrete_map={'spam': '#ff6b6b', 'ham': '#4ecdc4'}
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Word count distribution
                fig = px.box(
                    df, 
                    x='label', 
                    y='word_count',
                    title="Word Count Distribution",
                    color='label',
                    color_discrete_map={'spam': '#ff6b6b', 'ham': '#4ecdc4'}
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Word clouds
            st.markdown("### ☁️ Word Clouds")
            
            spam_texts = ' '.join(df[df['label'] == 'spam']['subject'] + ' ' + df[df['label'] == 'spam']['body'])
            ham_texts = ' '.join(df[df['label'] == 'ham']['subject'] + ' ' + df[df['label'] == 'ham']['body'])
            
            col1, col2 = st.columns(2)
            
            with col1:
                if spam_texts:
                    fig = create_word_cloud(spam_texts, "Spam Emails Word Cloud")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if ham_texts:
                    fig = create_word_cloud(ham_texts, "Ham Emails Word Cloud")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
            
        except FileNotFoundError:
            st.warning("Sample data not found for analytics")
    
    with tab3:
        st.markdown('<h2 class="sub-header">Sample Email Data</h2>', unsafe_allow_html=True)
        
        try:
            df = pd.read_csv('data/sample_emails.csv')
            
            # Filter options
            col1, col2 = st.columns(2)
            with col1:
                label_filter = st.selectbox("Filter by label:", ["All", "Spam", "Ham"])
            with col2:
                num_samples = st.slider("Number of samples to show:", 1, len(df), min(10, len(df)))
            
            # Apply filters
            if label_filter != "All":
                filtered_df = df[df['label'] == label_filter.lower()]
            else:
                filtered_df = df
            
            # Display samples
            display_df = filtered_df.head(num_samples)[['label', 'subject', 'body']]
            
            for idx, row in display_df.iterrows():
                with st.expander(f"Email {idx + 1} - {row['label'].upper()}"):
                    st.markdown(f"**Subject:** {row['subject']}")
                    st.markdown(f"**Body:** {row['body']}")
            
            # Download option
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Sample Data",
                data=csv,
                file_name="sample_emails.csv",
                mime="text/csv"
            )
            
        except FileNotFoundError:
            st.warning("Sample data not found")
    
    with tab4:
        st.markdown('<h2 class="sub-header">About This Application</h2>', unsafe_allow_html=True)
        
        st.markdown("""
        ### 🎯 Purpose
        This application uses machine learning to automatically classify emails as spam or legitimate (ham).
        It's designed to help users quickly identify potentially harmful or unwanted emails.
        
        ### 🔧 Technology Stack
        - **Frontend:** Streamlit
        - **Machine Learning:** Scikit-learn
        - **Text Processing:** NLTK
        - **Visualization:** Plotly
        - **Language:** Python
        
        ### 📊 Model Information
        - **Algorithm:** Multiple models trained and best one selected
        - **Features:** TF-IDF vectorization with text preprocessing
        - **Preprocessing:** Tokenization, stemming, stopword removal
        
        ### 🚀 Features
        - Real-time email classification
        - Confidence scores and probabilities
        - Interactive analytics dashboard
        - Sample data exploration
        - Professional UI/UX design
        
        ### 📈 Performance
        The model achieves high accuracy in distinguishing between spam and legitimate emails
        through advanced text preprocessing and machine learning techniques.
        
        ### 🔒 Privacy
        All text processing is done locally. No data is sent to external servers.
        """)
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #666; margin-top: 2rem;">
            <p>Built with ❤️ using Streamlit and Scikit-learn</p>
            <p>© 2025 Spam Email Classifier</p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
