"""Trading constants shared across layers, so no module has to import another layer's model code to get them."""
from datetime import time

COST, KAPPA = 0.0045, 0.5
CLOSE_UTC = time(8, 0)   # HOSE close 15:00 Asia/Ho_Chi_Minh = 08:00 UTC; forecast_cutoff = close of day t
