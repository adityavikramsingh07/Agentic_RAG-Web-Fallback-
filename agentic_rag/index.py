"""Finds the passages that fit a question: by words, and by meaning if embeddings are on."""

import math
from collections import Counter
from collections.abc import Callable, Sequence

from .documents import Passage
from .text import terms

Vector = Sequence[float]
Embedder = Callable[[list[str]], list[Vector]]


def fastembed_embedder(model: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    """A small model that runs on the CPU. It is downloaded once (about 70 MB)."""
    from fastembed import TextEmbedding  # an optional package

    encoder = TextEmbedding(model)
    return lambda texts: [vector.tolist() for vector in encoder.embed(texts)]


def cosine(a: Vector, b: Vector) -> float:
    size = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / size if size else 0.0


class Index:
    """BM25 word search, joined with vector search when an embedder is given."""

    K1, B = 1.5, 0.75

    def __init__(self, passages: list[Passage], embedder: Embedder | None = None):
        self.passages = passages
        self.embedder = embedder
        self.counts = [Counter(terms(f"{p.title} {p.text}")) for p in passages]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / len(passages) if passages else 0.0
        found_in = Counter(term for count in self.counts for term in count)
        self.weights = {
            term: math.log(1 + (len(passages) - n + 0.5) / (n + 0.5)) for term, n in found_in.items()
        }
        # A word that is in no passage is as important as the rarest word there is.
        self.rarest = math.log(1 + (len(passages) + 0.5) / 0.5)
        self.vectors = embedder([p.text for p in passages]) if embedder and passages else []

    def _by_words(self, question: str) -> list[int]:
        scores = {}
        for i, count in enumerate(self.counts):
            score = 0.0
            for term in set(terms(question)):
                if frequency := count[term]:
                    length = 1 - self.B + self.B * self.lengths[i] / self.average
                    score += self.weights[term] * frequency * (self.K1 + 1) / (frequency + self.K1 * length)
            if score:
                scores[i] = score
        return sorted(scores, key=scores.__getitem__, reverse=True)

    def _by_meaning(self, question: str) -> list[int]:
        if not self.embedder or not self.vectors:
            return []
        [query] = self.embedder([question])
        scores = [cosine(query, vector) for vector in self.vectors]
        return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)

    def search(self, question: str, limit: int = 4) -> list[Passage]:
        """The best passages. The two rankings are joined with reciprocal rank fusion."""
        joined: Counter[int] = Counter()
        for ranking in (self._by_words(question), self._by_meaning(question)):
            for rank, i in enumerate(ranking[:20]):
                joined[i] += 1 / (60 + rank)
        return [self.passages[i] for i, _ in joined.most_common(limit)]

    def coverage(self, question: str, passages: list[Passage]) -> float:
        """How much of the question the passages talk about, from 0 to 1.

        Rare words count more. The best single passage decides, because words spread over
        unrelated passages do not make an answer.
        """
        wanted = set(terms(question))
        total = sum(self.weights.get(term, self.rarest) for term in wanted)
        if not total:
            return 0.0
        best = 0.0
        for passage in passages:
            present = wanted & set(terms(f"{passage.title} {passage.text}"))
            best = max(best, sum(self.weights.get(term, self.rarest) for term in present) / total)
        return best
