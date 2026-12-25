import cv2, glob, os
import numpy as np
from ar_wordsearch.preprocessing import Preprocessor
from ar_wordsearch.grid import GridDetector
from ar_wordsearch.word_search import WordSearchSolver
from ar_wordsearch.words import load_words

words = load_words("data/examples/words.txt")
files = sorted(glob.glob("data/snapshots/*.png"), key=os.path.getmtime)[-10:]
for f in files:
    img = cv2.imread(f)
    g = GridDetector().detect(Preprocessor().process(img))
    if g is None:
        print(f"{os.path.basename(f)}: no grid")
        continue
    c = g.frame_corners
    side = np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)])
    s = WordSearchSolver().solve(g, words)
    print(f"{os.path.basename(f)}: {g.rows}x{g.cols}  cell ~ {side / g.cols:.1f} px  "
          f"found {len(s.found_words)}/9  exact {len(s.exact_words)}  rot {s.rotation_deg}")
