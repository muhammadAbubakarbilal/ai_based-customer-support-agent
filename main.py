import streamlit as st
import torch
from transformers import pipeline
import google.generativeai as genai
import os
import json
import pandas as pd
from datetime import datetime

# Set page config
st.set_page_config(
    page_title="AI Customer Support Assistant by Muhammad Abu bakar",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .stProgress .st-bo {
        background-color: #4CAF50;
    }
    .message-card {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        background-color: #f8f9fa;
        border-left: 4px solid #4CAF50;
    }
    .complaint { border-left-color: #f44336; }
    .refund { border-left-color: #ff9800; }
    .sales { border-left-color: #2196f3; }
    .delivery { border-left-color: #9c27b0; }
    .account { border-left-color: #00bcd4; }
    .query { border-left-color: #8bc34a; }
    .spam { border-left-color: #607d8b; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load AI models"""
    st.info("📥 Loading AI models... (First time may take a minute)")
    
    # Zero-shot classification model for categorization
    classifier = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=-1  # Use CPU
    )
    
    # Sentiment analysis model
    sentiment_analyzer = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=-1
    )
    
    return classifier, sentiment_analyzer

def categorize_message(message, classifier):
    """Categorize message into predefined categories"""
    categories = [
        "Complaint",
        "Refund/Return", 
        "Sales Inquiry",
        "Delivery Question",
        "Account/Technical Issue",
        "General Query",
        "Spam"
    ]
    
    try:
        result = classifier(message, categories, multi_label=False)
        category = result['labels'][0]
        confidence = result['scores'][0]
        return category, confidence
    except Exception as e:
        st.error(f"Classification error: {e}")
        return "General Query", 0.0

def analyze_sentiment(message, sentiment_analyzer):
    """Analyze sentiment of the message"""
    try:
        result = sentiment_analyzer(message)[0]
        label = result['label']
        score = result['score']
        
        # Map to our sentiment labels
        if label == "POSITIVE":
            sentiment = "Positive"
        elif label == "NEGATIVE":
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        # If score is borderline, mark as Neutral
        if 0.4 <= score <= 0.6:
            sentiment = "Neutral"
            
        return sentiment, score
    except Exception as e:
        st.error(f"Sentiment analysis error: {e}")
        return "Neutral", 0.5

def generate_auto_reply(message, category, sentiment):
    """Generate auto-reply based on category and sentiment"""
    
    # Base replies for each category and sentiment
    reply_templates = {
        "Complaint": {
            "Positive": "Thank you for your feedback. We appreciate you bringing this to our attention and will work to improve.",
            "Neutral": "We've received your complaint and will investigate this matter. Our team will contact you within 24 hours.",
            "Negative": "We sincerely apologize for the inconvenience. Our support team is addressing this issue and will reach out to you shortly."
        },
        "Refund/Return": {
            "Positive": "Thank you for your request. We'll process your refund/return and update you via email within 3-5 business days.",
            "Neutral": "Your refund/return request has been received. Please check your email for further instructions.",
            "Negative": "We apologize for the issue. Our returns team will assist you with the refund process within 24 hours."
        },
        "Sales Inquiry": {
            "Positive": "Thank you for your interest in our products! A sales representative will contact you with more information.",
            "Neutral": "We've received your inquiry. Our team will provide you with the requested information within 24 hours.",
            "Negative": "We appreciate your inquiry and would like to address any concerns. A sales specialist will contact you."
        },
        "Delivery Question": {
            "Positive": "Thank you for your patience. We're tracking your delivery and will update you with the latest status.",
            "Neutral": "We've received your delivery inquiry. Please check your email for tracking information.",
            "Negative": "We apologize for the delivery delay. Our logistics team is working to resolve this and will update you shortly."
        },
        "Account/Technical Issue": {
            "Positive": "Thank you for reporting this issue. Our technical team is working on a solution.",
            "Neutral": "We've received your technical issue report. Our support team will assist you within the next business day.",
            "Negative": "We apologize for the technical difficulties. Our engineers are investigating and will provide a solution ASAP."
        },
        "General Query": {
            "Positive": "Thank you for reaching out! We'll respond to your query within 24 hours.",
            "Neutral": "We've received your message and will respond to your query soon.",
            "Negative": "Thank you for your message. We'll address your concerns and get back to you promptly."
        },
        "Spam": {
            "Positive": "Thank you for your message. If this is a legitimate inquiry, please contact us through our official channels.",
            "Neutral": "Message received. For customer service, please visit our official support portal.",
            "Negative": "Message noted. Please contact us through proper channels for assistance."
        }
    }
    
    # Get the appropriate reply
    reply = reply_templates.get(category, reply_templates["General Query"]).get(
        sentiment, "Thank you for your message. We'll respond soon."
    )
    
    # Add personalization
    if "order" in message.lower() or "purchase" in message.lower():
        reply += " Please have your order number ready."
    
    return reply

def process_single_message(message, classifier, sentiment_analyzer):
    """Process a single message and return results"""
    if not message.strip():
        return None
    
    # Show processing status
    with st.spinner("🤖 AI is processing your message..."):
        # Step 1: Categorize
        category, cat_confidence = categorize_message(message, classifier)
        
        # Step 2: Analyze sentiment
        sentiment, sent_score = analyze_sentiment(message, sentiment_analyzer)
        
        # Step 3: Generate auto-reply
        auto_reply = generate_auto_reply(message, category, sentiment)
        
        # Prepare result
        result = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "message": message,
            "category": category,
            "category_confidence": f"{cat_confidence:.1%}",
            "sentiment": sentiment,
            "sentiment_score": f"{sent_score:.1%}",
            "auto_reply": auto_reply,
            "raw_confidence": cat_confidence,
            "raw_sentiment_score": sent_score
        }
        
        return result

def display_result(result):
    """Display results in a formatted way"""
    
    # Category color mapping
    category_colors = {
        "Complaint": "🔴",
        "Refund/Return": "🟠", 
        "Sales Inquiry": "🔵",
        "Delivery Question": "🟣",
        "Account/Technical Issue": "🟢",
        "General Query": "🟡",
        "Spam": "⚫"
    }
    
    # Sentiment emoji
    sentiment_emoji = {
        "Positive": "😊",
        "Neutral": "😐",
        "Negative": "😠"
    }
    
    st.markdown(f"""
    <div class="message-card {result['category'].lower().replace('/', '').replace(' ', '-')}">
        <h4>{category_colors.get(result['category'], '📋')} {result['category']} ({result['category_confidence']})</h4>
        <p><strong>Message:</strong> {result['message'][:100]}...</p>
        <p><strong>Sentiment:</strong> {sentiment_emoji.get(result['sentiment'], '😐')} {result['sentiment']} ({result['sentiment_score']})</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Auto-reply in a nice box
    with st.expander("📝 View Auto-Reply", expanded=True):
        st.info(result['auto_reply'])
        
        # Copy button functionality
        if st.button("📋 Copy Auto-Reply", key=f"copy_{result['timestamp']}"):
            st.code(result['auto_reply'], language=None)
            st.success("Auto-reply copied to clipboard!")

def main_app():
    """Main Streamlit application"""
    
    st.title("🤖 AI Customer Support Assistant by Muhammad Abu bakar")
    st.markdown("""
    Automatically process customer messages with AI:
    1. **Categorize** messages (Complaint, Refund, Sales, etc.)
    2. **Analyze** sentiment (Positive, Neutral, Negative)
    3. **Generate** professional auto-replies
    """)
    
    # Load models
    classifier, sentiment_analyzer = load_models()
    
    # Sidebar for sample messages and controls
    with st.sidebar:
        st.header("📊 Controls")
        
        # Sample messages
        st.subheader("📋 Sample Messages")
        samples = {
            "Angry Complaint": "I'm furious! The product arrived broken and your customer service hasn't responded in 3 days!",
            "Delivery Question": "Can you tell me when my order #12345 will be delivered? I need it by Friday.",
            "Happy Customer": "Just wanted to say your customer service team was amazing! So helpful!",
            "Technical Issue": "Your website keeps crashing when I try to update my payment information.",
            "Return Request": "I want to return the item I bought last month. What's your return policy?",
            "Spam": "WIN A FREE IPHONE!!! CLICK THIS LINK NOW!!!",
            "Sales Inquiry": "Do you offer discounts for bulk purchases of 50+ units?"
        }
        
        for name, message in samples.items():
            if st.button(f"📩 {name}", key=f"sample_{name}"):
                st.session_state.message_input = message
                st.rerun()
        
        st.divider()
        
        # Batch processing option
        st.subheader("📁 Batch Processing")
        uploaded_file = st.file_uploader("Upload messages (JSON/TXT)", type=['json', 'txt'])
        
        if uploaded_file:
            if st.button("🚀 Process Batch File"):
                try:
                    if uploaded_file.type == "application/json":
                        data = json.load(uploaded_file)
                        if isinstance(data, list):
                            messages = [item.get('message', item) if isinstance(item, dict) else item for item in data]
                        else:
                            messages = [data.get('message', str(data))]
                    else:
                        messages = uploaded_file.read().decode('utf-8').split('\n')
                    
                    st.session_state.batch_messages = messages
                    st.success(f"Loaded {len(messages)} messages for batch processing")
                except Exception as e:
                    st.error(f"Error loading file: {e}")
        
        st.divider()
        
        # Export options
        if 'results_history' in st.session_state and st.session_state.results_history:
            st.subheader("💾 Export Results")
            
            # Convert to DataFrame
            df = pd.DataFrame(st.session_state.results_history)
            
            # Download buttons
            csv = df.to_csv(index=False)
            json_data = df.to_json(orient='records', indent=2)
            
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="📥 CSV",
                    data=csv,
                    file_name="customer_messages_analysis.csv",
                    mime="text/csv"
                )
            with col2:
                st.download_button(
                    label="📥 JSON",
                    data=json_data,
                    file_name="customer_messages_analysis.json",
                    mime="application/json"
                )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("✍️ Enter Customer Message")
        
        # Message input
        message = st.text_area(
            "Paste or type customer message here:",
            height=150,
            value=st.session_state.get("message_input", ""),
            key="message_input",
            placeholder="e.g., 'My order hasn't arrived and it's been 2 weeks...'"
        )
        
        # Process button
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        with col_btn1:
            if st.button("🚀 Process Single Message", type="primary", use_container_width=True):
                if message.strip():
                    result = process_single_message(message, classifier, sentiment_analyzer)
                    if result:
                        # Initialize history if not exists
                        if 'results_history' not in st.session_state:
                            st.session_state.results_history = []
                        
                        # Add to history
                        st.session_state.results_history.append(result)
                        st.session_state.latest_result = result
                        st.success("✅ Message processed successfully!")
                        st.rerun()
                else:
                    st.warning("Please enter a message first!")
        
        with col_btn2:
            if st.button("🔄 Clear Input", use_container_width=True):
                st.session_state.message_input = ""
                st.rerun()
        
        with col_btn3:
            if st.button("📊 View History", use_container_width=True):
                st.session_state.show_history = not st.session_state.get('show_history', False)
                st.rerun()
        
        # Display latest result
        if 'latest_result' in st.session_state:
            st.divider()
            st.subheader("📊 Latest Result")
            display_result(st.session_state.latest_result)
    
    with col2:
        st.header("📈 Statistics")
        
        # Initialize session state for history if not exists
        if 'results_history' not in st.session_state:
            st.session_state.results_history = []
        
        history = st.session_state.results_history
        
        if history:
            # Calculate statistics
            total = len(history)
            
            # Sentiment distribution
            sentiments = [item['sentiment'] for item in history]
            pos_count = sentiments.count('Positive')
            neu_count = sentiments.count('Neutral')
            neg_count = sentiments.count('Negative')
            
            # Category distribution
            categories = [item['category'] for item in history]
            category_counts = {cat: categories.count(cat) for cat in set(categories)}
            
            # Display stats
            st.metric("Total Messages Processed", total)
            
            st.subheader("Sentiment Distribution")
            col_s1, col_s2, col_s3 = st.columns(3)
            with col_s1:
                st.metric("Positive", pos_count, f"{pos_count/total:.0%}")
            with col_s2:
                st.metric("Neutral", neu_count, f"{neu_count/total:.0%}")
            with col_s3:
                st.metric("Negative", neg_count, f"{neg_count/total:.0%}")
            
            st.subheader("Top Categories")
            for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True)[:3]:
                st.progress(count/total, text=f"{cat}: {count}")
        else:
            st.info("No messages processed yet. Process a message to see statistics here.")
        
        # Batch processing section
        if 'batch_messages' in st.session_state:
            st.divider()
            st.subheader("📦 Batch Processing")
            
            batch_messages = st.session_state.batch_messages
            if batch_messages and st.button(f"Process {len(batch_messages)} Messages"):
                batch_results = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, msg in enumerate(batch_messages):
                    if isinstance(msg, str) and msg.strip():
                        status_text.text(f"Processing message {i+1}/{len(batch_messages)}")
                        result = process_single_message(msg, classifier, sentiment_analyzer)
                        if result:
                            batch_results.append(result)
                        progress_bar.progress((i + 1) / len(batch_messages))
                
                # Add to history
                st.session_state.results_history.extend(batch_results)
                st.success(f"✅ Processed {len(batch_results)} messages!")
                del st.session_state.batch_messages
                st.rerun()
    
    # Show history if requested
    if st.session_state.get('show_history', False) and history:
        st.divider()
        st.header("📜 Processing History")
        
        for i, result in enumerate(reversed(history[-10:]), 1):  # Show last 10
            with st.expander(f"Message {len(history)-i+1}: {result['category']} ({result['timestamp']})"):
                st.write(f"**Message:** {result['message']}")
                st.write(f"**Category:** {result['category']} ({result['category_confidence']})")
                st.write(f"**Sentiment:** {result['sentiment']} ({result['sentiment_score']})")
                st.write(f"**Auto-Reply:** {result['auto_reply']}")
        
        if st.button("Clear History"):
            st.session_state.results_history = []
            st.session_state.latest_result = None
            st.rerun()
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: gray;">
        <p>Built with Muhammad Abu bakar as a practice project</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    # Initialize session state variables
    if 'message_input' not in st.session_state:
        st.session_state.message_input = ""
    if 'show_history' not in st.session_state:
        st.session_state.show_history = False
    
    main_app()