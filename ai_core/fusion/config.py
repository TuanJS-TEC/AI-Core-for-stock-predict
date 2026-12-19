"""Shared constants for the fusion layer. The two modules keep their own configs; this only joins them."""
from ai_core import paths

ROOT = paths.ROOT

STOCK_DIR = paths.PRICES
UNIVERSE = "ACB BID CTG FPT GAS HDB HPG MBB MSN MWG NVL SSI STB TCB VCB VHM VIC VNM VPB VRE".split()
HORIZONS = (2, 5)
DECISION_VERSION = "decision-v1-trend"

TEST_END = "2026-10-30"
from ai_core.trading import COST, KAPPA
