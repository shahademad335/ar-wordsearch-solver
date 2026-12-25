import cv2
import numpy as np
from .ar_renderer import word_colors


def status_lines(state, fps, words, results=None):
    state = getattr(state, 'value', state)
    words = list(words)
    found = [w for w in words if results is not None and w in results and results[w].found]
    missing = [w for w in words if w not in found]
    return [(f'State: {state} | FPS: {fps:.1f}', (240, 240, 240)),
            ('Found: ' + (', '.join(w + ('?' if results[w].uncertain else '') for w in found) or '-'), (100, 240, 130)),
            (('Missing: ' + (', '.join(missing) or '-')) if results is not None else 'Missing: pending reading', (120, 150, 255))]


def render_display(frame, state, fps, words, results=None, mirror=False):
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('Expected uint8 BGR frame')
    image = cv2.flip(frame, 1) if mirror else frame.copy()
    width = image.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(0.55, max(0.15, (width-16)/500))
    rows = []
    colors = word_colors(results)
    for line, color in status_lines(state, fps, words, results):
        if line.startswith('State:'):
            line += ' | Mirror: ' + ('ON' if mirror else 'OFF')
        tokens = [(token, colors.get(token.rstrip(',?'), color) if line.startswith('Found:') else color)
                  for token in line.split()]
        current = []
        x = 8
        for token, token_color in tokens:
            advance = cv2.getTextSize(token + ' ', font, scale, 1)[0][0]
            if current and x + advance > width - 8:
                rows.append(current)
                current, x = [], 8
            current.append((token, token_color, x))
            x += advance
        if current:
            rows.append(current)
    step = max(20, int(36*scale))
    panel = np.full((step*len(rows)+12, width, 3), 28, np.uint8)
    for i, row in enumerate(rows):
        for token, color, x in row:
            cv2.putText(panel, token, (x, step*(i+1)), font, scale, color, 1, cv2.LINE_AA)
    return np.vstack((image, panel))
