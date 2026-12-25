from __future__ import annotations

import argparse
import sys

from .app import App
from .preprocessing import DENOISE_METHODS, THRESHOLD_METHODS, PreprocessConfig
from .video_source import VideoSource
from .words import load_words


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ar_wordsearch", description="Real-Time AR Word Search Solver")
    p.add_argument("--source", default="0",
                   help="camera index (0, 1...), video file, image file, image folder or stream URL")
    p.add_argument("--words", default=None, help="text file with one word per line")
    p.add_argument("--mirror", action="store_true", help="flip the frame horizontally (mirrored webcams)")
    p.add_argument("--debug", action="store_true", help="start with the debug view on")
    p.add_argument("--width", type=int, default=1280, help="camera width")
    p.add_argument("--height", type=int, default=720, help="camera height")
    p.add_argument("--detect-width", type=int, default=640, help="width of the downscaled copy for detection")
    p.add_argument("--filter", choices=DENOISE_METHODS, default="gaussian")
    p.add_argument("--threshold", choices=THRESHOLD_METHODS, default="adaptive")
    p.add_argument("--clahe", action="store_true")
    p.add_argument("--no-loop", action="store_true", help="stop at the end of a video / image folder")
    p.add_argument("--snapshots", default="data/snapshots", help="folder for snapshots")
    p.add_argument("--results", default="results", help="folder for FPS reports")
    p.add_argument("--headless", action="store_true", help="no window (benchmarking / tests)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = never)")
    p.add_argument("--legacy", action="store_true", help="use the original T1-T3 application")
    return p


def main(argv=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw)

    if not args.legacy:
        from . import ar_app
        try:
            return ar_app.main(raw)
        except (FileNotFoundError, RuntimeError, ValueError) as e:
            print(f"[error] {e}", file=sys.stderr)
            return 1

    words = []
    if args.words:
        words = load_words(args.words)
        print(f"[words] {len(words)} words: {', '.join(words)}")

    try:
        source = VideoSource(args.source, args.width, args.height, loop=not args.no_loop)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    print(f"[source] {source}  size={source.size}  fps={source.nominal_fps:.0f}")

    config = PreprocessConfig(
        detect_width=args.detect_width,
        denoise=args.filter,
        threshold=args.threshold,
        use_clahe=args.clahe,
    )
    app = App(source, config, words=words, mirror=args.mirror, debug=args.debug,
              snapshot_dir=args.snapshots, results_dir=args.results,
              headless=args.headless, max_frames=args.max_frames)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
