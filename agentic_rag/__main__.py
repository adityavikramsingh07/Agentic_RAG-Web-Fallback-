"""Command line: python -m agentic_rag "your question" --file notes.pdf"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .documents import DocumentError, load_document
from .graph import ask
from .index import Index
from .llm import choose_model
from .web import choose_web_search

SAMPLE = Path(__file__).parent.parent / "samples" / "library-guide.md"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="agentic_rag", description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--file", action="append", type=Path, help="a PDF, TXT or MD file, can be given again")
    parser.add_argument("--no-web", action="store_true", help="answer from the files only")
    args = parser.parse_args()

    try:
        passages = [p for path in args.file or [SAMPLE] for p in load_document(path.name, path.read_bytes())]
    except (OSError, DocumentError) as error:
        print(error, file=sys.stderr)
        return 1

    web = None if args.no_web else choose_web_search()[1]
    result = ask(args.question, Index(passages), choose_model(), web)
    print(result["answer"])
    for number, source in result["sources"]:
        print(f"\n[{number}] {source.title} ({source.place})")
    print("\nSteps:")
    for step in result["steps"]:
        print(f"  - {step}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
