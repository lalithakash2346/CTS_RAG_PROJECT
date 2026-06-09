from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from agent import router, verifier

from openai import OpenAI
from dotenv import load_dotenv

import os
import datetime

load_dotenv()


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)


client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


query = input("Ask a question: ")


decision = router(query)

print(f"\nAgent Decision: {decision}")


with open(
    "logs/query_logs.txt",
    "a",
    encoding="utf-8"
) as file:

    file.write(
        f"{datetime.datetime.now()} | "
        f"{query} | "
        f"{decision}\n"
    )


if decision == "CLARIFY":

    print("\nPlease provide more details.")
    exit()


if decision == "DIRECT_ANSWER":

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": query
            }
        ]
    )

    print("\nAnswer:\n")
    print(response.choices[0].message.content)

    exit()


results = db.similarity_search(
    query,
    k=3
)


if not verifier(results):

    print(
        "\nI could not find the answer in the documents."
    )

    exit()


context = "\n\n".join(
    [doc.page_content for doc in results]
)


prompt = f"""
You are a Policy & Process Copilot.

Answer ONLY using the provided context.

If the answer is not found in the context,
respond exactly:

I could not find the answer in the documents.

Context:
{context}

Question:
{query}
"""


response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)


print("\nAnswer:\n")
print(response.choices[0].message.content)

sources = set()

for doc in results:
    sources.add(
        doc.metadata.get(
            "source",
            "Unknown"
        )
    )

print("\nSources Used:\n")

for source in sources:
    print(source)