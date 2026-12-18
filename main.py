"""Command-line runner.

Usage:
  python main.py --text "You won a free prize! Click now"
  python main.py --file examples/sample_inputs.txt
  python main.py            (interactive mode)
"""
import argparse
import json
from analyzer import MessageAnalyzer


def show(r: dict):
    print(f"\nInput     : {r['input']}")
    print(f"Spam?     : {r['spam_label']} ({r['spam_confidence']:.2%})")
    print(f"Sentiment : {r['sentiment']} ({r['sentiment_confidence']:.2%})")


def main():
    p = argparse.ArgumentParser(description="Spam + sentiment analyzer")
    p.add_argument("--text", help="single message to analyze")
    p.add_argument("--file", help="text file, one message per line")
    p.add_argument("--out", default="examples/sample_outputs.json", help="where to save results for --file")
    args = p.parse_args()

    print("Loading models (first run downloads them, please wait)...")
    a = MessageAnalyzer()
    print(f"Running on device: {a.device}")

    if args.text:
        show(a.analyze(args.text))
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        results = [a.analyze(l) for l in lines]
        for r in results:
            show(r)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved {len(results)} results to {args.out}")
    else:
        print("Interactive mode. Type a message (or 'quit').")
        while True:
            t = input("\n> ").strip()
            if t.lower() in ("quit", "exit", ""):
                break
            show(a.analyze(t))


if __name__ == "__main__":
    main()
