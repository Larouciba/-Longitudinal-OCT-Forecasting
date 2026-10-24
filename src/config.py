"""Shared paths and constants.

Defaults assume the layout described in README.md (``data/`` and ``runs/`` next
to ``src/``). Override any of them with environment variables:

    OLIVES_ROOT    image root that contains Prime_FULL/ and TREX DME/
    OLIVES_LABELS  path to Clinical_Data_Images.xlsx
    OCT_RUNS       directory for checkpoints and evaluation outputs
"""
import os

SRC = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SRC)

DATA = os.environ.get(
    "OLIVES_ROOT", os.path.join(REPO, "data", "OLIVES", "OLIVES"))
CSV = os.environ.get(
    "OLIVES_LABELS",
    os.path.join(REPO, "data", "OLIVES", "OLIVES_Dataset_Labels",
                 "full_labels", "Clinical_Data_Images.xlsx"))
RUNS = os.environ.get("OCT_RUNS", os.path.join(REPO, "runs"))

K = 3   # number of historical visits
