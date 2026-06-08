"""Price book for recording and querying trade-price history.

Tracks both individual trade prices and per-timestep ask/bid spreads.
"""

import numpy as np


class PriceBook:
    """Records and queries price history for all goods.

    Attributes
    ----------
    price_history_A : list of float
        Time-ordered list of every trade-clearing price for good A.
    price_history_B : list of float
        Time-ordered list of every trade-clearing price for good B.
    ask_history_A, ask_history_B : list of float
        Mean ask prices per time-step.
    bid_history_A, bid_history_B : list of float
        Mean bid prices per time-step.
    """

    def __init__(self) -> None:
        self.price_history_A: list[float] = []
        self.price_history_B: list[float] = []
        self.ask_history_A: list[float] = []
        self.ask_history_B: list[float] = []
        self.bid_history_A: list[float] = []
        self.bid_history_B: list[float] = []

    # ── record individual trades ─────────────────────────────────────────

    def record_trade(self, good: str, price: float) -> None:
        """Record a single trade-clearing price.

        Parameters
        ----------
        good : {"A", "B"}
        price : float
        """
        if good == "A":
            self.price_history_A.append(price)
        elif good == "B":
            self.price_history_B.append(price)
        else:
            raise ValueError(f"Unknown good: {good!r}")

    def record_trades(self, trades: list[dict]) -> None:
        """Record every trade in a list of trade records.

        Parameters
        ----------
        trades : list of dict
            Each dict must have keys ``"good"`` and ``"clearing_price"``.
        """
        for t in trades:
            self.record_trade(t["good"], t["clearing_price"])

    # ── record per-timestep spreads ──────────────────────────────────────

    def record_timestep_prices(
        self,
        t: int,
        all_asks_A: np.ndarray,
        all_asks_B: np.ndarray,
        all_bids_A: np.ndarray,
        all_bids_B: np.ndarray,
    ) -> None:
        """Record mean ask and bid prices for a single time-step.

        Parameters
        ----------
        t : int
            Time-step index (informational; stored implicitly by position).
        all_asks_A, all_asks_B : np.ndarray, shape (N,)
            Ask prices posted by every agent for each good.
        all_bids_A, all_bids_B : np.ndarray, shape (N,)
            Bid prices posted by every agent for each good.
        """
        # Use > 0 filter so dead / inactive agents are ignored
        mask_A_ask = all_asks_A > 0
        mask_B_ask = all_asks_B > 0
        mask_A_bid = all_bids_A > 0
        mask_B_bid = all_bids_B > 0

        self.ask_history_A.append(
            float(np.mean(all_asks_A[mask_A_ask])) if mask_A_ask.any() else np.nan
        )
        self.ask_history_B.append(
            float(np.mean(all_asks_B[mask_B_ask])) if mask_B_ask.any() else np.nan
        )
        self.bid_history_A.append(
            float(np.mean(all_bids_A[mask_A_bid])) if mask_A_bid.any() else np.nan
        )
        self.bid_history_B.append(
            float(np.mean(all_bids_B[mask_B_bid])) if mask_B_bid.any() else np.nan
        )

    # ── queries ──────────────────────────────────────────────────────────

    def get_recent_prices(self, good: str, window: int = 10) -> np.ndarray:
        """Return the most recent *window* trade-clearing prices for a good.

        Parameters
        ----------
        good : {"A", "B"}
        window : int
            Number of recent trades to return (capped by available history).

        Returns
        -------
        np.ndarray, shape (min(window, len(history)),)
        """
        hist = self.price_history_A if good == "A" else self.price_history_B
        return np.array(hist[-window:])

    def get_price_variance(self, good: str, window: int = 10) -> float:
        """Return the variance of trade-clearing prices in the recent window.

        Parameters
        ----------
        good : {"A", "B"}
        window : int

        Returns
        -------
        float
            Variance.  Returns ``np.nan`` when fewer than 2 trades exist in
            the window.
        """
        prices = self.get_recent_prices(good, window)
        if len(prices) < 2:
            return float("nan")
        return float(np.var(prices, ddof=0))

    def get_ask_bid_spread(self, good: str, window: int = 10) -> float:
        """Return the mean ask-bid spread over the recent *window* time-steps.

        Parameters
        ----------
        good : {"A", "B"}
        window : int

        Returns
        -------
        float
            Mean spread (ask − bid).  ``np.nan`` if no data.
        """
        ask_hist = self.ask_history_A if good == "A" else self.ask_history_B
        bid_hist = self.bid_history_A if good == "A" else self.bid_history_B

        asks = np.array(ask_hist[-window:])
        bids = np.array(bid_hist[-window:])

        valid = ~np.isnan(asks) & ~np.isnan(bids)
        if not valid.any():
            return float("nan")

        spreads = asks[valid] - bids[valid]
        return float(np.mean(spreads))
