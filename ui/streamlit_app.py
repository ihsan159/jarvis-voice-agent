"""Streamlit front end for the JARVIS FastAPI backend.

    uvicorn jarvis.api.server:app          # terminal 1
    streamlit run ui/streamlit_app.py      # terminal 2
"""

import os

import httpx
import streamlit as st

API = os.environ.get("JARVIS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="JARVIS", page_icon="🤖")
st.title("JARVIS")
st.caption("Personal AI voice agent. Computer actions are only available in the CLI, where you can confirm them.")

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.session_id = None

with st.sidebar:
    st.subheader("Voice")
    speak_replies = st.toggle("Speak replies", value=True)
    st.subheader("Memory")
    try:
        for fact in httpx.get(f"{API}/memory/facts", timeout=5).json():
            st.write(f"#{fact['id']} {fact['text']}")
    except httpx.HTTPError:
        st.error(f"Backend not reachable at {API}")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

prompt = st.chat_input("Ask JARVIS...")
recording = st.audio_input("Or talk to JARVIS")
if recording is not None and not prompt:
    key = hash(recording.getvalue())
    if st.session_state.get("last_audio") != key:
        st.session_state.last_audio = key
        r = httpx.post(f"{API}/transcribe", files={"file": ("rec.wav", recording.getvalue(), "audio/wav")}, timeout=120)
        prompt = r.json().get("text") if r.is_success else None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            r = httpx.post(f"{API}/chat", json={"text": prompt, "session_id": st.session_state.session_id}, timeout=180)
        if r.is_success:
            data = r.json()
            st.session_state.session_id = data["session_id"]
            st.write(data["text"])
            for ev in data["tool_events"]:
                st.caption(f"tool: {ev['name']}{' (error)' if ev['is_error'] else ''}")
            st.session_state.messages.append({"role": "assistant", "content": data["text"]})
            if speak_replies and data["text"]:
                audio = httpx.post(f"{API}/speak", json={"text": data["text"]}, timeout=120)
                if audio.is_success:
                    st.audio(audio.content, format="audio/wav", autoplay=True)
        else:
            st.error(r.text)
