"""Pretty-print the contents of one or more pickle files.

Usage:
    uv run python cs336_basics/view_pickle.py cs336_basics/vocab_data.pkl
    uv run python cs336_basics/view_pickle.py cs336_basics/*.pkl -n 50
    uv run python cs336_basics/view_pickle.py vocab_data.pkl -n 0    # show everything
"""

import argparse
import pickle
import pprint
from pathlib import Path


def describe(obj) -> str:
    """Short type/size summary, e.g. 'dict (256 items)'."""
    name = type(obj).__name__
    try:
        return f"{name} ({len(obj)} items)"
    except TypeError:
        return name


def show(obj, limit: int) -> None:
    """Print obj, truncating top-level dicts/sequences to `limit` entries (0 = no limit)."""
    if isinstance(obj, dict):
        items = list(obj.items())
        shown = items if limit == 0 else items[:limit]
        for k, v in shown:
            print(f"  {k!r}: {v!r}")
        remaining = len(items) - len(shown)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        items = list(obj)
        shown = items if limit == 0 else items[:limit]
        width = len(str(len(items)))
        for i, v in enumerate(shown):
            print(f"  [{i:>{width}}] {v!r}")
        remaining = len(items) - len(shown)
    else:
        pprint.pprint(obj)
        remaining = 0

    if remaining > 0:
        print(f"  ... ({remaining} more not shown; use -n 0 to show all)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the contents of pickle files.")
    parser.add_argument("paths", nargs="+", type=Path, help="pickle file(s) to read")
    parser.add_argument(
        "-n", "--limit", type=int, default=20, help="max top-level entries to print (0 = all, default 20)"
    )
    args = parser.parse_args()

    for path in args.paths:
        print(f"=== {path} ===")
        try:
            with open(path, "rb") as f:
                obj = pickle.load(f)
        except Exception as e:  # noqa: BLE001 - report and move on to the next file
            print(f"  error: {e}\n")
            continue
        print(f"  type: {describe(obj)}")
        
        mx_len = 0
        longest_token = ''
        
        pprint.pprint(obj)
        
        for thing, other_thing in list(obj.items()):
            s = other_thing.decode("utf-8", errors="ignore")
            if(len(s) > mx_len):
                mx_len = len(s)
                longest_token = s
            
        print('longest token:', longest_token)
        # show(obj, args.limit)


if __name__ == "__main__":
    main()
