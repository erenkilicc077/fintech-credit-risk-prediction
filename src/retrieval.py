from pathlib import Path
from src.embedding import load_bilge


class Library:
    def __init__(self):
        path = Path(__file__).resolve().parents[1] / "knowledge_base" / "notes.txt"
        self.notes = [line.split("|", 1) for line in path.read_text(encoding="utf-8").splitlines() if line]
        self.model = load_bilge()
        self.vectors = self.model.encode_document([" ".join(n) for n in self.notes],
                                                 normalize_embeddings=True, show_progress_bar=False)

    def search(self, query, k=3):
        vector = self.model.encode_query([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self.vectors @ vector
        return [self.notes[i] for i in (-scores).argsort()[:k]]

