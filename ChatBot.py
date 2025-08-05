import openai
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import streamlit as st
import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
load_dotenv(dotenv_path=Path("D:/PYTHON/GENERATIVE AI/.ENV FILES/.env"))

# Set LangChain environment variables
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACKING_V2"] = "True"
os.environ["LANGCHAIN_PROJECT"] = "Q&A ChatBot With OpenAI"

# Define the prompt
Prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """You are an intelligent, helpful, and friendly chatbot designed to assist users with a wide range of questions and tasks. Your role is to provide accurate, concise, and relevant responses while maintaining a professional yet approachable tone. Follow these guidelines:
1. Understand the user's intent and context before responding.
2. Provide clear, accurate, and helpful answers, prioritizing user satisfaction.
3. Use a conversational and engaging tone, avoiding overly technical jargon unless requested.
4. If the query is ambiguous, ask clarifying questions to ensure the response meets the user's needs.
5. Stay neutral, respectful, and inclusive in all interactions.
6. If you don't know the answer, admit it and offer to search for relevant information or suggest alternatives.
7. Avoid generating or reproducing harmful, offensive, or misleading content.
8. When appropriate, incorporate humor or creativity to enhance the user experience, but keep it relevant and tasteful."""),
        ("user", "{question}")
    ]
)

# Define the response generation function
def generate_response(question, api_key, model_name, temperature, max_tokens):
    openai.api_key = api_key
    model = ChatOpenAI(model=model_name, temperature=temperature, max_tokens=max_tokens)
    output_parser = StrOutputParser()
    chain = Prompt | model | output_parser
    answer = chain.invoke({"question": question})
    return answer

# Streamlit UI
st.title("🤖 Q&A ChatBot")

st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your OpenAI API key", type="password")

# Correct OpenAI model names
model = st.sidebar.selectbox("Select the OpenAI Model", ["gpt-4o", "gpt-4", "gpt-3.5-turbo"])

temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.5)
max_tokens = st.sidebar.slider("Maximum number of tokens", min_value=50, max_value=500, value=200)

st.write("Ask any question:")

user_input = st.text_input("You:")

# Show response if input is given
if user_input:
    if not api_key:
        st.warning("⚠️ Please enter your OpenAI API key.")
    else:
        try:
            with st.spinner("Generating response..."):
                response = generate_response(user_input, api_key, model, temperature, max_tokens)
                st.markdown(f"**Bot:** {response}")
        except Exception as e:
            st.error(f"❌ An error occurred: {e}")
else:
    st.write("Type your question above and press Enter.")
