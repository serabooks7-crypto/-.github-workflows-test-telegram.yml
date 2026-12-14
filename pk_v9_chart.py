
def _draw_order_blocks(ax, data, x):
    """
    Visual-only Order Block Drawing Engine.

    Classic Bullish OB:
    Last bearish candle before bullish displacement.

    Classic Bearish OB:
    Last bullish candle before bearish displacement.

    Shadow OB:
    Wick-based portion of the same OB candle.

    IMPORTANT:
    These drawings do not affect signal generation.
    """

    count = len(data)

    if count < 3:
        return

    candle_width = (x[1] - x[0]) * 0.68
    start = max(1, count - 90)

    for i in range(start, count - 1):

        candle = data.iloc[i]
        next_candle = data.iloc[i + 1]

        open_price = float(candle["open"])
        close_price = float(candle["close"])
        high_price = float(candle["high"])
        low_price = float(candle["low"])

        next_open = float(next_candle["open"])
        next_close = float(next_candle["close"])

        body = abs(close_price - open_price)
        candle_range = high_price - low_price

        if candle_range <= 0:
            continue

        next_body = abs(next_close - next_open)

        displacement = next_body >= body * 1.2

        # =====================================
        # BULLISH ORDER BLOCK
        # =====================================

        bullish_ob = (
            close_price < open_price
            and next_close > next_open
            and next_close > high_price
            and displacement
        )

        if bullish_ob:

            bottom = low_price
            top = max(open_price, close_price)

            # Classic Bullish OB
            ax.add_patch(Rectangle(
                (x[i] - candle_width / 2, bottom),
                candle_width,
                max(top - bottom, candle_range * 0.03),
                facecolor="#16a34a",
                edgecolor="#22c55e",
                alpha=0.20,
                linewidth=1
            ))

            ax.text(
                x[i],
                top,
                "Bullish OB",
                color="#22c55e",
                fontsize=7,
                ha="center",
                va="bottom"
            )

            # Bullish Shadow OB
            shadow_top = low_price + candle_range * 0.25

            ax.add_patch(Rectangle(
                (x[i] - candle_width / 2, bottom),
                candle_width,
                max(shadow_top - bottom, candle_range * 0.03),
                facecolor="#86efac",
                edgecolor="#86efac",
                alpha=0.35,
                linewidth=0.7
            ))

            ax.text(
                x[i],
                bottom,
                "Shadow OB",
                color="#86efac",
                fontsize=6,
                ha="center",
                va="top"
            )

        # =====================================
        # BEARISH ORDER BLOCK
        # =====================================

        bearish_ob = (
            close_price > open_price
            and next_close < next_open
            and next_close < low_price
            and displacement
        )

        if bearish_ob:

            bottom = min(open_price, close_price)
            top = high_price

            # Classic Bearish OB
            ax.add_patch(Rectangle(
                (x[i] - candle_width / 2, bottom),
                candle_width,
                max(top - bottom, candle_range * 0.03),
                facecolor="#dc2626",
                edgecolor="#ef4444",
                alpha=0.20,
                linewidth=1
            ))

            ax.text(
                x[i],
                bottom,
                "Bearish OB",
                color="#ef4444",
                fontsize=7,
                ha="center",
                va="top"
            )

            # Bearish Shadow OB
            shadow_bottom = high_price - candle_range * 0.25

            ax.add_patch(Rectangle(
                (x[i] - candle_width / 2, shadow_bottom),
                candle_width,
                max(top - shadow_bottom, candle_range * 0.03),
                facecolor="#fca5a5",
                edgecolor="#fca5a5",
                alpha=0.35,
                linewidth=0.7
            ))

            ax.text(
                x[i],
                top,
                "Shadow OB",
                color="#fca5a5",
                fontsize=6,
                ha="center",
                va="bottom"
            )
