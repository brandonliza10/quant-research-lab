import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Simulation settings: 1,000 traders, 500 trades each
n_sims = 1000
n_trades = 500

# 1. Normal world (clean bell curve, slight positive edge)
normal_returns = np.random.normal(loc=0.005, scale=0.04, size=(n_sims, n_trades))

# 2. Real-world Fat Tails (Student-t distribution with df=3, scaled to same volatility)
fat_tail_returns = np.random.standard_t(df=3, size=(n_sims, n_trades)) * (0.04 / np.sqrt(3)) + 0.005

# Optimal Kelly fraction ~ mean / variance
kelly_f = 0.005 / (0.04 ** 2)  # ~3.125x leverage

def simulate_wealth(returns, leverage):
    # Cap single-trade loss at -100% (bankruptcy)
    trade_growth = np.maximum(1 + leverage * returns, 0.0)
    return np.cumprod(trade_growth, axis=1)

wealth_normal = simulate_wealth(normal_returns, kelly_f)
wealth_fat_tail = simulate_wealth(fat_tail_returns, kelly_f)
wealth_half_kelly = simulate_wealth(fat_tail_returns, kelly_f * 0.5)

print(f"Full Kelly (Normal World) Median Final Wealth: {np.median(wealth_normal[:, -1]):.2f}x")
print(f"Full Kelly (Fat-Tail World) Median Final Wealth: {np.median(wealth_fat_tail[:, -1]):.2f}x")
print(f"Half Kelly (Fat-Tail World) Median Final Wealth: {np.median(wealth_half_kelly[:, -1]):.2f}x")

# Plot median paths
plt.figure(figsize=(10, 5))
plt.plot(np.median(wealth_normal, axis=0), label="Full Kelly (Normal Distribution)")
plt.plot(np.median(wealth_fat_tail, axis=0), label="Full Kelly (Fat Tails - Real World)")
plt.plot(np.median(wealth_half_kelly, axis=0), label="Half Kelly (Fat Tails - Safer)")
plt.yscale("log")
plt.title("Why Quants Use Fractional Kelly: Normal vs. Fat-Tail Market Returns")
plt.xlabel("Number of Trades")
plt.ylabel("Median Portfolio Growth (Log Scale)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("kelly_comparison.png", dpi=150)
plt.show()


