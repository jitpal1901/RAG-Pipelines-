from practise_2 import RAGbot

if __name__ == "__main__":
    print("Initialising RAGBot...\n")
    rag = RAGbot()
    print("Reading and embedding data...\n")
    rag.read_and_embed(path="data/")

    print(
        "Hi, I'm your RAGbot. Ask me anything about Jupiter, Ada Lovelace, or CRISPR\n"
    )

    while True:
        query = input("Me:")
        response = rag.ask(query=query)
        print(f"RAGBot: {response}\n")
