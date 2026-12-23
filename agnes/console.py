"""Console formatting helpers.

What it does: Prints the banner, section titles and tables you see during a run.
Changed from v4.2: Moved unchanged, except that the version comes from agnes/__init__.py and
    the student number is gone.
Why: Keeps display code away from the science.
"""

from __future__ import annotations

from . import __version__


class Console:
    """Plain ASCII progress output."""

    WIDTH = 70

    @staticmethod
    def banner():
        w = Console.WIDTH
        print()
        print("+" + "-" * w + "+")
        print("|" + f"A.G.N.E.S. v{__version__}".center(w) + "|")
        print("|" + "Adaptive Grid Neural Engineering System".center(w) + "|")
        print("|" + "Smart Grid Stability Intelligence".center(w) + "|")
        print("|" + "".center(w) + "|")
        print("|" + "Husain Ali Al Hashem".center(w) + "|")
        print("|" + "University of Portsmouth, 2025 to 2026".center(w) + "|")
        print("+" + "-" * w + "+")
        print()

    @staticmethod
    def section(title: str):
        pad = Console.WIDTH - len(title) - 4
        print(f"\n  {title}  " + "." * max(pad, 4))

    @staticmethod
    def subsection(title: str):
        print(f"  | {title}")

    @staticmethod
    def kv(label: str, value):
        print(f"    {label}: {value}")

    @staticmethod
    def done(msg: str = "Complete"):
        print(f"  + {msg}")

    @staticmethod
    def table(headers, rows, col_widths=None):
        if col_widths is None:
            col_widths = [
                max(len(str(h)), max((len(str(r[i])) for r in rows), default=4)) for i, h in enumerate(headers)
            ]
        print("    " + "  ".join(h.ljust(w) for h, w in zip(headers, col_widths)))
        print("    " + "  ".join("-" * w for w in col_widths))
        for row in rows:
            print("    " + "  ".join(str(v).ljust(w) for v, w in zip(row, col_widths)))
