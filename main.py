"""Weather Lab - desktop weather app that learns from history.

    python main.py                 # database in ~/.weather_lab/weather.db
    python main.py --db my.db
"""
import argparse

from weatherlab.ui.app import App


def main():
    ap = argparse.ArgumentParser(description="Weather Lab")
    ap.add_argument("--db", help="path to the SQLite database (default ~/.weather_lab/weather.db)")
    args = ap.parse_args()
    App(args.db).mainloop()


if __name__ == "__main__":
    main()
