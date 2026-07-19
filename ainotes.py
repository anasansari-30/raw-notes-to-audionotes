import torch
import os
import gradio as gr
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from transformers import pipeline
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from gtts import gTTS


# Read File:

file_path = "C:\\ai_projects\\ibm_course\\module_5\\lab3\\notes1.txt"

with open(file_path, "r") as file:
    raw_notes = file.read()
    # print(raw_notes)

# Chunking:
txt_spitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap=100
)
chunks = txt_spitter.split_text(raw_notes)
print(f"Total Number of Chunks: {len(chunks)}")

# LLM:

client = Groq()

def llm_groq(chunk_text):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        temperature=0.4,
        messages=[
            {
                "role": "system",
                "content": """You are rewriting technical AI engineering notes into natural spoken language for an audio recording.
                    Rules:
                        - Explain concepts as if teaching a friend during a casual conversation
                        - NEVER include code blocks, code syntax, or symbols
                        - Instead, DESCRIBE what code does in plain spoken English
                        - If the notes contain EXAMPLE outputs or sample conversations (like example chatbot responses about random topics), clearly frame them as "for example, if someone asked the AI about X, it might respond with Y" — don't present them as standalone facts
                        - Keep technical accuracy
                        - This is ONE PART of longer notes — don't add intros/outros
                    """
            },
            {
                "role": "user",
                "content": chunk_text
            },
        ],
        max_tokens=2000,
    )

    result = response.choices[0].message.content
    return result

# Entire rewritten Notes:
full_rewrite = ""
for i,chunk in enumerate(chunks,1):
    print(f"Processign Chunk {i}/{len(chunks)}")
    rewritten = llm_groq(chunk)
    full_rewrite += rewritten + "\n"


# Text to speech:
converter = gTTS(full_rewrite,lang='en')
converter.save("notes1_audio.mp3")


