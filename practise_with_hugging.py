import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import logging

load_dotenv()

logging.basicConfig(
    filename="./log_hug.txt",
    filemode="a",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s")

#### Loading of Data

loader = DirectoryLoader(
    "data/",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
)
doc_load = loader.load()

#### chunking of data 
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunk_splitting = chunks.split_documents(doc_load)

#### Embedding 
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},)


#### llm model
GROQ_MODEL = "openai/gpt-oss-120b"
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

if Path("./chromadb2").exists():
    shutil.rmtree("./chromadb2")

#### vector DB #####

vector_db = Chroma.from_documents(
    documents=chunk_splitting, embedding=embedding_model,
    persist_directory="./chromadb2"
)

retriever = vector_db.as_retriever(    search_type="similarity",
    search_kwargs={"k": 5})

####### Query search###########
query = "what happened in encoder-decoder attention"
context_data = retriever.invoke(query)

context_similarity = vector_db.similarity_search_with_score (query, k = 5)

for doxc,score in context_similarity:
    print(f"Score - {score}| Chunk - {doxc.page_content}")

doc_context =    "\n\n".join([ x.page_content  for x in context_data])

#### llm response

llm_response = client.chat.completions.create(
    model = GROQ_MODEL,
           messages=[
        {
            "role": "system",
            "content": (
                "Only answer the question from the provided context. "
                "If you are not able to find the answer, respond 'No answer found.'"
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{doc_context}\n\nQuestion: {query}",
        },
    ],
    temperature=0,
)

answer = llm_response.choices[0].message.content
print(answer)