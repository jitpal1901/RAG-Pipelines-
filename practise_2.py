import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import logging

load_dotenv()

### logging

logging.basicConfig(filename="./log.txt",
                    filemode="a",
                    level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")


class EmbeddingsAdaptor(Embeddings):
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.embedding_model = embedding_model
        self.embeddings = SentenceTransformer(embedding_model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embeddings.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embeddings.encode([text], normalize_embeddings=True)[0].tolist()


class RAGbot:
    def __init__(
        self,
        emd_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gemini-3.6-flash",
    ):
        self.emd_model = emd_model
        self.llm_model = llm_model
        self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        self.vector_db: Chroma | None = None

    def read_and_embed(self, path: str = "data/"):
        loader = DirectoryLoader(
            path,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8", "autodetect_encoding": True},
        )
        loader_data = loader.load()

        # Chunking
        self.chunking_str = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=100
        )
        self.text_chunking = self.chunking_str.split_documents(loader_data)

        # Vector DB
        ### checking chromadb exist as loading again and again will duplicate the chunk

        if Path("./chromadb").exists():
            shutil.rmtree("./chromadb")

        self.vector_db = Chroma.from_documents(
            documents=self.text_chunking,
            embedding=EmbeddingsAdaptor(self.emd_model),
            persist_directory="./chromadb",
        )

    def ask(self, query: str) -> str:
        docs = self.vector_db.similarity_search(query, k=5)
        context_data = "\n\n".join(doc.page_content for doc in docs)
        
        ### checking the context it is getting from Chroma db
        docs_similarity_score = self.vector_db.similarity_search_with_score(
            query,k=5
        )
        
        for doc,score in docs_similarity_score:
            print(f"rank {score} : data : {doc.page_content}")
            logging.info(
                "Score %.5f | Content %s",
                score,
                doc.page_content
            )
            

        ######################################################
          
        response = self.client.models.generate_content(
            model=self.llm_model,
            contents=f"Context:\n{context_data}\n\nQuestion: {query}",
            config={
                "system_instruction": (
                    "Only answer the question from the provided context. "
                    "If you are not able to find the answer, respond 'No answer found.'"
                )
            },
        )
        return response.text


if __name__ == "__main__":
    rag = RAGbot()
    rag.read_and_embed("data/")
    question = "what was the age of Ada Lovelace and when Ada Byron was having affair and with whom"

    answer = rag.ask(question)
    print(answer)