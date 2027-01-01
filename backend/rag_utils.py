
from langchain_openai import ChatOpenAI
import os

import re, math
from collections import Counter

STOP = set("a an the is are was be to of in on at for and or i my me it do does can "
           "what how when who which if with your you that this there from will should".split())

def words(text):
    return [re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w
            for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

# Rank chunks by shared keywords (BM25)
def keyword_search(query, docs):
    counts = [Counter(words(d.page_content)) for d in docs]
    sizes = [sum(c.values()) for c in counts]
    avg = sum(sizes) / len(sizes)
    scores = [0.0] * len(docs)
    for w in set(words(query)):
        n = sum(w in c for c in counts)
        if n:
            idf = math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
            for i, c in enumerate(counts):
                scores[i] += idf * c[w] * 2.5 / (c[w] + 1.5 * (0.25 + 0.75 * sizes[i] / avg))
    order = sorted(range(len(docs)), key=lambda i: -scores[i])
    return [docs[i] for i in order if scores[i] > 0]

# Combine keyword and vector search, then return the full policy sections
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    docs = [vectorstore.docstore.search(i) for i in vectorstore.index_to_docstore_id.values()]
    key = lambda d: (d.metadata["source"], d.metadata["section"])

    def sections(results):
        return list(dict.fromkeys(key(d) for d in results))

    by_keyword = sections(keyword_search(query, docs))
    by_meaning = sections(vectorstore.similarity_search(query, k=20))

    # Take results from each list in turn, skipping repeats
    chosen = []
    for i in range(max(len(by_keyword), len(by_meaning))):
        for ranking in (by_keyword, by_meaning):
            if i < len(ranking) and ranking[i] not in chosen:
                chosen.append(ranking[i])

    return [
        "Content:\n" + "\n".join(d.page_content for d in docs if key(d) == s)
        + f"\n\nMetadata:\n{{'source': '{s[0]}'}}"
        for s in chosen[:k]
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks, model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about AuroraStay hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, deadlines, fees, exclusions, limitations, or exceptions.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent charges, refund amounts, deadlines, room features, conditions, or exceptions.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    # Retry if the API returns a temporary error
    return model.with_retry(stop_after_attempt=5).invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
