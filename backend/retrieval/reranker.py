import logging
import numpy as np
from sentence_transformers import CrossEncoder

log = logging.getLogger(__name__)

class LegalReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model_name = model_name
        self._model = None
        self._is_ready = False
        
    def load(self):
        try:
            log.info(f"Loading CrossEncoder reranker: {self.model_name}")
            self._model = CrossEncoder(self.model_name)
            self._is_ready = True
            log.info("CrossEncoder loaded successfully.")
        except BaseException as e:
            log.error(f"Failed to load reranker: {e}")
            
    def rerank(self, query: str, texts: list[str]) -> list[float]:
        """
        Takes a query and a list of texts, returns a list of reranking scores.
        """
        if not self._is_ready or not self._model:
            log.warning("Reranker not loaded, returning zeros.")
            return [0.0] * len(texts)
            
        if not texts:
            return []
            
        pairs = [[query, text] for text in texts]
        scores = self._model.predict(pairs)
        
        if isinstance(scores, np.ndarray):
            scores = scores.tolist()
            
        return scores
        
    @property
    def is_ready(self) -> bool:
        return self._is_ready

reranker = LegalReranker()
