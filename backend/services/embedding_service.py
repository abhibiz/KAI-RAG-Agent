from typing import Iterable, List

from openai import OpenAI

from backend.config import load_settings


class EmbeddingService:
    def __init__(self):
        settings = load_settings()
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.embedding_model

    def embed_texts(self, texts: Iterable[str], batch_size: int = 64) -> List[List[float]]:
        text_list = list(texts)
        embeddings: List[List[float]] = []
        for i in range(0, len(text_list), batch_size):
            batch = text_list[i : i + batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            embeddings.extend([item.embedding for item in response.data])
        return embeddings

