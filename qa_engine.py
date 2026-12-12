from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline


class PDFQABot:
    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.qa = pipeline("question-answering", model="deepset/roberta-base-squad2")
        self.chunks = []
        self.chunk_embeddings = None

    def load_pdf(self, path, size=150, overlap=30):
        reader = PdfReader(path)
        text = " ".join(page.extract_text() or "" for page in reader.pages)
        words = text.split()
        step = size - overlap
        self.chunks = [" ".join(words[i:i + size]) for i in range(0, len(words), step)]
        self.chunk_embeddings = self.embedder.encode(self.chunks, convert_to_tensor=True)
        return len(self.chunks)

    def retrieve(self, question, k=3):
        q_emb = self.embedder.encode(question, convert_to_tensor=True)
        hits = util.semantic_search(q_emb, self.chunk_embeddings, top_k=k)[0]
        return [self.chunks[h["corpus_id"]] for h in hits]

    def answer(self, question):
        if not question.strip():
            return "Please enter a question.", 0.0
        context = " ".join(self.retrieve(question))
        result = self.qa(question=question, context=context)
        return result["answer"], round(result["score"], 2)


if __name__ == "__main__":
    bot = PDFQABot()
    n = bot.load_pdf("data/sample.pdf")
    print(f"Loaded {n} chunks")
    while True:
        q = input("\nAsk a question (or 'quit'): ").strip()
        if not q:
            print("Please type a question.")
            continue
        if q.lower() == "quit":
            break
        print(bot.answer(q))