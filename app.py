import streamlit as st
import subprocess
import sys

st.title("Policy & Process Copilot")

question = st.text_input("Ask a Question")

if st.button("Submit"):

    result = subprocess.run(
        [sys.executable, "rag.py"],
        input=question + "\n",
        text=True,
        capture_output=True
    )

    st.write("Output:")
    st.code(result.stdout)

    if result.stderr:
        st.write("Error:")
        st.code(result.stderr)