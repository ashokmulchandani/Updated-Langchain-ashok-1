import requests
import streamlit as st

def get_azure_response(input_text):
    response = requests.post(
        "http://localhost:8000/essay/invoke",
        json={'input': {'topic': input_text}}
    )
    return response.json()['output']['content']

def get_ollama_response(input_text):
    response = requests.post(
        "http://localhost:8000/poem/invoke",
        json={'input': {'topic': input_text}}
    )
    return response.json()['output']

## Streamlit framework
st.title('Langchain API Demo — Azure OpenAI + Ollama Llama 3.2')
input_text = st.text_input("Write an essay on (Azure OpenAI GPT-4o-mini)")
input_text1 = st.text_input("Write a poem on (Ollama Llama 3.2 - Local)")

if input_text:
    st.write(get_azure_response(input_text))

if input_text1:
    st.write(get_ollama_response(input_text1))
