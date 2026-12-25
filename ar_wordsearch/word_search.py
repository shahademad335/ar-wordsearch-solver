from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .grid import DIRECTIONS, GridResult
from .letter_reader import CellReading, LetterReader, LetterReaderConfig


def rotated_to_orig(
    r_rot: int,
    c_rot: int,
    orig_rows: int,
    orig_cols: int,
    rotation_deg: int,
) -> Tuple[int, int]:
    rot = rotation_deg % 360
    if rot == 0:
        return (r_rot, c_rot)
    if rot == 90:
        return (orig_rows - 1 - c_rot, r_rot)
    if rot == 180:
        return (orig_rows - 1 - r_rot, orig_cols - 1 - c_rot)
    if rot == 270:
        return (c_rot, orig_cols - 1 - r_rot)
    raise ValueError(f"Unsupported rotation: {rotation_deg}")


def orig_to_rotated(
    r_orig: int,
    c_orig: int,
    orig_rows: int,
    orig_cols: int,
    rotation_deg: int,
) -> Tuple[int, int]:
    rot = rotation_deg % 360
    if rot == 0:
        return (r_orig, c_orig)
    if rot == 90:
        return (c_orig, orig_rows - 1 - r_orig)
    if rot == 180:
        return (orig_rows - 1 - r_orig, orig_cols - 1 - c_orig)
    if rot == 270:
        return (orig_cols - 1 - c_orig, r_orig)
    raise ValueError(f"Unsupported rotation: {rotation_deg}")


@dataclass
class CellSubstitution:

    row: int
    col: int
    read_letter: str
    used_letter: str
    read_conf: float
    used_conf: float
    candidate_rank: int


@dataclass
class WordOccurrence:

    word: str
    start: Tuple[int, int]
    direction: str
    cells: List[Tuple[int, int]]
    grid_cells: List[Tuple[int, int]]
    score: float
    uncertain: bool = False
    substitutions: List[CellSubstitution] = field(default_factory=list)


@dataclass
class WordResult:

    word: str
    found: bool
    uncertain: bool
    is_palindrome: bool
    occurrences: List[WordOccurrence] = field(default_factory=list)

    @property
    def start(self) -> Optional[Tuple[int, int]]:
        return self.occurrences[0].start if self.occurrences else None

    @property
    def direction(self) -> Optional[str]:
        return self.occurrences[0].direction if self.occurrences else None

    @property
    def cells(self) -> List[Tuple[int, int]]:
        return self.occurrences[0].cells if self.occurrences else []

    @property
    def grid_cells(self) -> List[Tuple[int, int]]:
        return self.occurrences[0].grid_cells if self.occurrences else []

    @property
    def score(self) -> float:
        return self.occurrences[0].score if self.occurrences else 0.0


@dataclass
class TolerantSearchConfig:

    max_substitutions: int = 2
    low_conf_threshold: float = 0.88
    max_conf_gap: float = 0.16
    min_candidate_conf: float = 0.55
    min_word_mean_conf: float = 0.65
    max_total_gap: float = 0.22


@dataclass
class SolveResult:

    rotation_deg: int
    rows: int
    cols: int
    orig_rows: int
    orig_cols: int
    readings: List[List[CellReading]]
    letters: List[List[str]]
    mean_confidence: float
    word_results: Dict[str, WordResult]
    orientation_scores: Dict[int, Dict[str, float]] = field(default_factory=dict)

    @property
    def found_words(self) -> List[str]:
        return [w for w, res in self.word_results.items() if res.found]

    @property
    def exact_words(self) -> List[str]:
        return [w for w, res in self.word_results.items() if res.found and not res.uncertain]

    @property
    def uncertain_words(self) -> List[str]:
        return [w for w, res in self.word_results.items() if res.found and res.uncertain]

    @property
    def not_found_words(self) -> List[str]:
        return [w for w, res in self.word_results.items() if not res.found]


class WordSearchEngine:

    def __init__(self, tolerant_config: Optional[TolerantSearchConfig] = None):
        self.tolerant_config = tolerant_config or TolerantSearchConfig()

    @staticmethod
    def _dedup_palindromes(
        occurrences: List[WordOccurrence],
        is_palindrome: bool,
    ) -> List[WordOccurrence]:
        if not is_palindrome or len(occurrences) <= 1:
            return occurrences
        seen = set()
        kept: List[WordOccurrence] = []
        ordered = sorted(occurrences, key=lambda o: (o.start, o.direction))
        for occ in ordered:
            fwd = tuple(occ.cells)
            rev = tuple(reversed(occ.cells))
            key = fwd if fwd <= rev else rev
            if key in seen:
                continue
            seen.add(key)
            kept.append(occ)
        return kept

    def _map_grid_cells(
        self,
        cells: List[Tuple[int, int]],
        orig_rows: int,
        orig_cols: int,
        rotation_deg: int,
    ) -> List[Tuple[int, int]]:
        return [rotated_to_orig(r, c, orig_rows, orig_cols, rotation_deg) for r, c in cells]

    def search_word(
        self,
        readings: List[List[CellReading]],
        word: str,
        orig_rows: Optional[int] = None,
        orig_cols: Optional[int] = None,
        rotation_deg: int = 0,
    ) -> WordResult:
        target = "".join(ch for ch in word.strip().upper() if ch.isalpha())
        if not readings or not readings[0] or not target:
            return WordResult(word=target, found=False, uncertain=False, is_palindrome=False, occurrences=[])

        R, C = len(readings), len(readings[0])
        o_rows = orig_rows if orig_rows is not None else (C if rotation_deg % 180 == 90 else R)
        o_cols = orig_cols if orig_cols is not None else (R if rotation_deg % 180 == 90 else C)
        L = len(target)
        is_pal = L > 1 and target == target[::-1]

        exact_hits: List[WordOccurrence] = []
        for r in range(R):
            for c in range(C):
                if readings[r][c].letter != target[0]:
                    continue
                for dir_name, (dr, dc) in DIRECTIONS.items():
                    end_r = r + (L - 1) * dr
                    end_c = c + (L - 1) * dc
                    if not (0 <= end_r < R and 0 <= end_c < C):
                        continue
                    ok = True
                    cells: List[Tuple[int, int]] = [(r, c)]
                    confs = [readings[r][c].confidence]
                    for i in range(1, L):
                        nr, nc = r + i * dr, c + i * dc
                        cell = readings[nr][nc]
                        if cell.letter != target[i]:
                            ok = False
                            break
                        cells.append((nr, nc))
                        confs.append(cell.confidence)
                    if ok:
                        mean_c = sum(confs) / float(L)
                        exact_hits.append(
                            WordOccurrence(
                                word=target,
                                start=(r, c),
                                direction=dir_name,
                                cells=cells,
                                grid_cells=self._map_grid_cells(cells, o_rows, o_cols, rotation_deg),
                                score=round(mean_c, 4),
                                uncertain=False,
                                substitutions=[],
                            )
                        )

        exact_hits = self._dedup_palindromes(exact_hits, is_pal)
        if exact_hits:
            exact_hits.sort(key=lambda o: (-o.score, o.start, o.direction))
            return WordResult(
                word=target,
                found=True,
                uncertain=False,
                is_palindrome=is_pal,
                occurrences=exact_hits,
            )

        cfg = self.tolerant_config
        allowed_subs = 0 if L <= 2 else (1 if L <= 4 else min(cfg.max_substitutions, 2))
        if allowed_subs <= 0:
            return WordResult(word=target, found=False, uncertain=False, is_palindrome=is_pal, occurrences=[])

        tolerant_hits: List[WordOccurrence] = []
        for r in range(R):
            for c in range(C):
                for dir_name, (dr, dc) in DIRECTIONS.items():
                    end_r = r + (L - 1) * dr
                    end_c = c + (L - 1) * dc
                    if not (0 <= end_r < R and 0 <= end_c < C):
                        continue

                    subs: List[CellSubstitution] = []
                    cells = []
                    confs = []
                    total_gap = 0.0
                    ok = True

                    for i in range(L):
                        nr, nc = r + i * dr, c + i * dc
                        cell = readings[nr][nc]
                        want = target[i]
                        if cell.letter == want:
                            cells.append((nr, nc))
                            confs.append(cell.confidence)
                            continue

                        if len(subs) >= allowed_subs:
                            ok = False
                            break

                        matched_cand: Optional[Tuple[int, float]] = None
                        for rank_idx, (cand_ch, cand_conf) in enumerate(cell.candidates[1:], start=2):
                            if cand_ch == want:
                                matched_cand = (rank_idx, cand_conf)
                                break
                        if matched_cand is None:
                            ok = False
                            break

                        rank_idx, cand_conf = matched_cand
                        gap = cell.confidence - cand_conf
                        if cand_conf < cfg.min_candidate_conf:
                            ok = False
                            break
                        if cell.confidence >= cfg.low_conf_threshold and gap > cfg.max_conf_gap * 0.5:
                            ok = False
                            break
                        if gap > cfg.max_conf_gap or (total_gap + gap) > cfg.max_total_gap:
                            ok = False
                            break

                        total_gap += gap
                        subs.append(
                            CellSubstitution(
                                row=nr,
                                col=nc,
                                read_letter=cell.letter,
                                used_letter=want,
                                read_conf=cell.confidence,
                                used_conf=cand_conf,
                                candidate_rank=rank_idx,
                            )
                        )
                        cells.append((nr, nc))
                        confs.append(cand_conf)

                    if not ok or not subs:
                        continue
                    mean_c = sum(confs) / float(L)
                    if mean_c < cfg.min_word_mean_conf:
                        continue

                    tolerant_hits.append(
                        WordOccurrence(
                            word=target,
                            start=(r, c),
                            direction=dir_name,
                            cells=cells,
                            grid_cells=self._map_grid_cells(cells, o_rows, o_cols, rotation_deg),
                            score=round(mean_c, 4),
                            uncertain=True,
                            substitutions=subs,
                        )
                    )

        tolerant_hits = self._dedup_palindromes(tolerant_hits, is_pal)
        if tolerant_hits:
            tolerant_hits.sort(
                key=lambda o: (
                    len(o.substitutions),
                    sum(s.read_conf - s.used_conf for s in o.substitutions),
                    -o.score,
                )
            )
            return WordResult(
                word=target,
                found=True,
                uncertain=True,
                is_palindrome=is_pal,
                occurrences=tolerant_hits,
            )

        return WordResult(word=target, found=False, uncertain=False, is_palindrome=is_pal, occurrences=[])

    def search_all(
        self,
        readings: List[List[CellReading]],
        words: Sequence[str],
        orig_rows: Optional[int] = None,
        orig_cols: Optional[int] = None,
        rotation_deg: int = 0,
    ) -> Dict[str, WordResult]:
        results: Dict[str, WordResult] = {}
        for raw_w in words:
            w = "".join(ch for ch in raw_w.strip().upper() if ch.isalpha())
            if not w or w in results:
                continue
            results[w] = self.search_word(
                readings,
                w,
                orig_rows=orig_rows,
                orig_cols=orig_cols,
                rotation_deg=rotation_deg,
            )
        return results


class WordSearchSolver:

    def __init__(
        self,
        reader: Optional[LetterReader] = None,
        engine: Optional[WordSearchEngine] = None,
        reader_config: Optional[LetterReaderConfig] = None,
        tolerant_config: Optional[TolerantSearchConfig] = None,
    ):
        self.reader = reader or LetterReader(reader_config)
        self.engine = engine or WordSearchEngine(tolerant_config)

    def solve(self, grid: GridResult, words: Sequence[str] = ()) -> SolveResult:
        all_readings = self.reader.read_grid_all_orientations(
            grid.warped, grid.rows, grid.cols, grid.cell_size
        )

        best_key = (-1, -1, -1.0, -1.0)
        best_rot = 0
        best_readings = all_readings[0]
        best_word_results: Dict[str, WordResult] = {}
        orientation_scores: Dict[int, Dict[str, float]] = {}

        for rot, readings_rot in all_readings.items():
            word_res = self.engine.search_all(
                readings_rot,
                words,
                orig_rows=grid.rows,
                orig_cols=grid.cols,
                rotation_deg=rot,
            )
            exact_cnt = sum(1 for r in word_res.values() if r.found and not r.uncertain)
            total_cnt = sum(1 for r in word_res.values() if r.found)
            matched_score_sum = sum(r.score for r in word_res.values() if r.found)
            confs = [c.confidence for row in readings_rot for c in row if c.letter != "?"]
            mean_conf = sum(confs) / float(max(len(confs), 1))

            orientation_scores[rot] = {
                "exact_found": float(exact_cnt),
                "total_found": float(total_cnt),
                "matched_score_sum": round(matched_score_sum, 4),
                "mean_confidence": round(mean_conf, 4),
            }

            key = (exact_cnt, total_cnt, matched_score_sum, mean_conf)
            if key > best_key:
                best_key = key
                best_rot = rot
                best_readings = readings_rot
                best_word_results = word_res

        letters = [[c.letter for c in row] for row in best_readings]
        mean_conf = orientation_scores[best_rot]["mean_confidence"]
        return SolveResult(
            rotation_deg=best_rot,
            rows=len(best_readings),
            cols=len(best_readings[0]) if best_readings else 0,
            orig_rows=grid.rows,
            orig_cols=grid.cols,
            readings=best_readings,
            letters=letters,
            mean_confidence=mean_conf,
            word_results=best_word_results,
            orientation_scores=orientation_scores,
        )
