from .letter_reader import CellReading
from .word_search import WordSearchEngine


class CachedWordSearch:
    def __init__(self, words):
        self.words = tuple(words)
        self.engine = WordSearchEngine()
        self.reset()

    def reset(self):
        self.key = None
        self.results = {}
        self.search_count = 0
        self.cache_hits = 0

    def update(self, letters, candidates=None):
        key = tuple(tuple(row) for row in letters)
        if not key or not key[0] or any(len(row) != len(key[0]) for row in key):
            raise ValueError('Expected a nonempty rectangular letter matrix')
        if key == self.key:
            self.cache_hits += 1
            return self.results, False
        if candidates is not None and len(candidates) != len(key)*len(key[0]):
            raise ValueError('Candidate count does not match matrix')
        readings = []
        for r, row in enumerate(key):
            cells = []
            for c, ch in enumerate(row):
                options = [(ch, 1.0)] if candidates is None else list(candidates[r*len(row)+c])
                if not options or options[0][0] != ch:
                    raise ValueError('Candidates must start with accepted letter')
                cells.append(CellReading(row=r, col=c, letter=ch, confidence=options[0][1],
                                         candidates=options, raw_candidates=options.copy()))
            readings.append(cells)
        results = self.engine.search_all(readings, self.words)
        self.key, self.results = key, results
        self.search_count += 1
        return results, True
