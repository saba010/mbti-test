import streamlit as st
import joblib
import numpy as np

st.set_page_config(
    page_title="Autism Screening App",
    page_icon="🧠",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load('autism_predictor.pkl')

model = load_model()

st.title("🧠 Autism Screening Questionnaire")
st.markdown("""
This  tool uses machine learning to screen for autism spectrum traits based on the AQ-10 questionnaire.
**Answer all questions below to get your screening results.**
""")

# Questionnaire data
questions = [
    "I often notice small sounds when others do not",
    "I usually concentrate more on the whole picture, rather than the small details", 
    "I find it easy to do more than one thing at once",
    "If there is an interruption, I can switch back to what I was doing very quickly",
    "I find it easy to 'read between the lines' when someone is talking to me",
    "I know how to tell if someone listening to me is getting bored",
    "When I'm reading a story, I find it difficult to work out the characters' intentions",
    "I like to collect information about categories of things",
    "I find it easy to work out what someone is thinking or feeling just by looking at their face",
    "I find it difficult to work out people's intentions"
]

if 'answers' not in st.session_state:
    st.session_state.answers = [None] * len(questions)
if 'submitted' not in st.session_state:
    st.session_state.submitted = False


    st.info("This tool is for educational purposes only and not a medical diagnosis.")

st.header("AQ-10 Questionnaire")

for i, question in enumerate(questions):
    col1, col2 = st.columns([3, 1])
    with col1:
        st.write(f"**{i+1}. {question}**")
    with col2:
        answer = st.radio(
            "Answer:",
            ["No", "Yes"],
            key=f"q_{i}",
            horizontal=True,
            index=None  
        )
        if answer == "Yes":
            st.session_state.answers[i] = 1
        elif answer == "No":
            st.session_state.answers[i] = 0
        else:
            st.session_state.answers[i] = None

answered_count = sum(1 for answer in st.session_state.answers if answer is not None)
progress = answered_count / len(questions)
st.progress(progress)
st.write(f"Progress: {answered_count}/{len(questions)} questions answered")

if all(answer is not None for answer in st.session_state.answers):
    if st.button("Get Results", type="primary", use_container_width=True):
        st.session_state.submitted = True
        
        total_score = sum(st.session_state.answers)
        input_data = st.session_state.answers + [total_score]
        
        probability = model.predict_proba([input_data])
        autism_prob = probability[0][1] * 100
        
        st.markdown("---")
        st.header("Your Results")
        
        if autism_prob > 50:
            st.success(f"🎉 **Hey lucky you - you might be autistic!**")
            st.write(f"**Probability: {autism_prob:.1f}%**")
        else:
            st.error(f"😔 **Unfortunately, you are a normal person!**")
            st.write(f"**Probability of having autism: {autism_prob:.1f}%**")
        
        if st.button("🔄 Take Test Again", use_container_width=True):
            st.session_state.answers = [None] * len(questions)
            st.session_state.submitted = False
            st.rerun()

else:
    st.warning("Please answer all questions to see your results.")

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
<small>
<b>Disclaimer:</b> This screening tool is for educational and research purposes only. 
It is not a diagnostic instrument. Always consult qualified healthcare professionals for medical advice.
</small>
</div>
""", unsafe_allow_html=True)