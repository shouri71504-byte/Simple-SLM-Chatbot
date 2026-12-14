import streamlit as st
 
# ✅ MUST be first Streamlit command
st.set_page_config(page_title="AI Chatbot", layout="wide")
 
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
 
# Load model
model_path = "gpt2"
 
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    return tokenizer, model
 
tokenizer, model = load_model()
 
# 🎨 Custom Dark UI Styling
st.markdown("""
<style>
body {
    background-color: #0e1117;
}
.chat-container {
    max-width: 800px;
    margin: auto;
}
.user-msg {
    background-color: #1f77ff;
    color: white;
    padding: 10px;
    border-radius: 12px;
    margin: 8px 0;
    text-align: right;
}
.bot-msg {
    background-color: #262730;
    color: white;
    padding: 10px;
    border-radius: 12px;
    margin: 8px 0;
    text-align: left;
}
</style>
""", unsafe_allow_html=True)
 
st.title("🤖Chatbot")
st.caption("Conversational AI powered by your trained model")
 
# Chat history
if "history" not in st.session_state:
    st.session_state.history = []
 
# Input box
user_input = st.text_input("Type your message...")
 
if user_input:
    prompt = f"User: {user_input}\nAssistant:"
    inputs = tokenizer(prompt, return_tensors="pt")
 
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.2,
            no_repeat_ngram_size=2,
            pad_token_id=tokenizer.eos_token_id
        )
 
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
 
    # Extract response
    response = full_text.split("Assistant:")[-1].strip()
 
    if response == "":
        response = "I'm still learning. Please try asking differently."
 
    # Save chat
    st.session_state.history.append(("user", user_input))
    st.session_state.history.append(("bot", response))
 
# Display chat history
for role, msg in st.session_state.history:
    if role == "user":
        st.markdown(f'<div class="user-msg">{msg}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-msg">{msg}</div>', unsafe_allow_html=True)
 