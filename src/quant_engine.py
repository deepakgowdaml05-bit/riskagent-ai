from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

DEFAULT_PORTFOLIO_VALUE = 10_000_000.0
TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_FREE_RATE = 0.0425


@dataclass(frozen=True)
class AssetProfile:
    ticker: str
    asset_class: str
    weight: float
    equity_beta: float
    modified_duration: float
    convexity: float
    vol_sensitivity: float


@dataclass(frozen=True)
class OptionPosition:
    name: str
    underlying: str
    option_type: Literal["call", "put"]
    spot: float
    strike: float
    time_to_maturity: float
    risk_free_rate: float
    volatility: float
    dividend_yield: float
    contracts: int
    contract_multiplier: int = 100


DEFAULT_ASSET_PROFILES: dict[str, AssetProfile] = {
    "SPY": AssetProfile("SPY", "US Large Cap Equity", 0.30, 1.00, 0.40, 0.0, -0.012),
    "QQQ": AssetProfile("QQQ", "US Tech Growth Equity", 0.20, 1.24, 1.15, 0.0, -0.018),
    "NVDA": AssetProfile("NVDA", "Semiconductor Equity", 0.10, 1.68, 1.50, 0.0, -0.025),
    "JPM": AssetProfile("JPM", "US Financials Equity", 0.10, 1.12, -0.35, 0.0, -0.014),
    "TLT": AssetProfile("TLT", "Long-Duration Treasury", 0.15, -0.18, 16.50, 320.0, -0.008),
    "GLD": AssetProfile("GLD", "Gold Commodity", 0.08, 0.08, 1.20, 0.0, 0.022),
    "HYG": AssetProfile("HYG", "High-Yield Credit", 0.07, 0.48, 3.85, 18.0, -0.028),
}

DEFAULT_OPTION_BOOK: tuple[OptionPosition, ...] = (
    OptionPosition(
        name="SPY Protective Put",
        underlying="SPY",
        option_type="put",
        spot=580.0,
        strike=545.0,
        time_to_maturity=0.25,
        risk_free_rate=DEFAULT_RISK_FREE_RATE,
        volatility=0.18,
        dividend_yield=0.013,
        contracts=45,
    ),
    OptionPosition(
        name="QQQ Covered Call",
        underlying="QQQ",
        option_type="call",
        spot=505.0,
        strike=535.0,
        time_to_maturity=0.25,
        risk_free_rate=DEFAULT_RISK_FREE_RATE,
        volatility=0.22,
        dividend_yield=0.006,
        contracts=-25,
    ),
)


def generate_synthetic_prices(
    n_days: int = TRADING_DAYS_PER_YEAR,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate correlated multi-asset daily close prices for fallback or simulation."""
    rng = np.random.default_rng(seed)
    tickers = list(DEFAULT_ASSET_PROFILES.keys())
    start_prices = np.array([580.0, 505.0, 138.0, 242.0, 91.5, 245.0, 79.2], dtype=float)
    drifts = np.array([0.00045, 0.00055, 0.00090, 0.00040, 0.00005, 0.00035, 0.00020])
    vols = np.array([0.0105, 0.0138, 0.0295, 0.0145, 0.0102, 0.0095, 0.0048])
    eq_betas = np.array([0.92, 0.90, 0.72, 0.68, -0.28, 0.12, 0.65])
    rt_betas = np.array([-0.15, -0.25, -0.22, 0.18, -0.90, -0.25, -0.30])
    idio_weights = np.sqrt(np.maximum(0.05, 1.0 - eq_betas**2 - rt_betas**2))

    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    prices = np.zeros((n_days, len(tickers)), dtype=float)
    current = start_prices.copy()

    for idx in range(n_days):
        f_eq = rng.standard_normal()
        f_rt = rng.standard_normal()
        idio = rng.standard_normal(len(tickers))
        vol_scale = 1.75 if (65 <= idx <= 80 or 180 <= idx <= 192) else 1.0
        z = eq_betas * f_eq + rt_betas * f_rt + idio_weights * idio
        ret = drifts + vols * vol_scale * z
        current = np.round(current * np.exp(ret), 2)
        prices[idx] = current

    return pd.DataFrame(prices, index=pd.DatetimeIndex(dates, name="date"), columns=tickers)


def load_portfolio_prices(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load historical asset prices from CSV or generate a synthetic dataset."""
    resolved = Path(csv_path) if csv_path is not None else Path("data/sample_portfolio.csv")
    if not resolved.exists():
        return generate_synthetic_prices()

    df = pd.read_csv(resolved, parse_dates=["date"])
    if "date" not in df.columns:
        raise ValueError("Portfolio CSV must contain a 'date' column.")
    df = df.sort_values("date").set_index("date")
    numeric_df = df.select_dtypes(include=[np.number]).dropna(how="all")
    if numeric_df.empty:
        raise ValueError("Portfolio CSV contains no valid numeric price series.")
    return numeric_df.ffill().dropna()


def normalize_weights(
    columns: list[str],
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Align and normalize portfolio weights to match available asset columns."""
    if weights is None:
        raw = {col: DEFAULT_ASSET_PROFILES[col].weight if col in DEFAULT_ASSET_PROFILES else 0.0 for col in columns}
    else:
        raw = {col: float(weights.get(col, 0.0)) for col in columns}

    total = sum(raw.values())
    if total <= 0:
        equal_weight = 1.0 / len(columns)
        return {col: equal_weight for col in columns}
    return {col: val / total for col, val in raw.items()}


def compute_asset_returns(
    prices: pd.DataFrame,
    method: Literal["simple", "log"] = "simple",
) -> pd.DataFrame:
    """Compute daily asset returns from a price DataFrame."""
    if len(prices) < 2:
        raise ValueError("At least two price observations are required to compute returns.")
    if method == "log":
        returns = np.log(prices / prices.shift(1))
    else:
        returns = prices.pct_change()
    return returns.dropna(how="any")


def compute_portfolio_returns(
    asset_returns: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Compute weighted daily portfolio return series."""
    aligned_weights = normalize_weights(list(asset_returns.columns), weights)
    weight_vector = np.array([aligned_weights[col] for col in asset_returns.columns], dtype=float)
    portfolio_ret = asset_returns.to_numpy(dtype=float) @ weight_vector
    return pd.Series(portfolio_ret, index=asset_returns.index, name="portfolio_return")


def calculate_var_metrics(
    portfolio_returns: pd.Series,
    portfolio_value: float = DEFAULT_PORTFOLIO_VALUE,
    confidence_levels: tuple[float, ...] = (0.95, 0.99),
    holding_period_days: int = 1,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> dict[str, Any]:
    """Compute Historical Simulation VaR, Parametric VaR, Expected Shortfall, and portfolio stats."""
    if portfolio_returns.empty:
        raise ValueError("Portfolio return series cannot be empty.")
    if portfolio_value <= 0:
        raise ValueError("Portfolio value must be positive.")
    if holding_period_days < 1:
        raise ValueError("Holding period must be at least 1 day.")

    clean_returns = portfolio_returns.dropna().astype(float)
    mean_daily = float(clean_returns.mean())
    std_daily = float(clean_returns.std(ddof=1))
    sqrt_t = float(np.sqrt(holding_period_days))

    historical_var: dict[str, dict[str, float]] = {}
    parametric_var: dict[str, dict[str, float]] = {}
    expected_shortfall: dict[str, dict[str, float]] = {}

    for conf in confidence_levels:
        if not 0.5 < conf < 1.0:
            raise ValueError(f"Confidence level {conf} must be strictly between 0.5 and 1.0.")
        label = f"{int(round(conf * 100))}%"
        tail_pct = (1.0 - conf) * 100.0

        hist_quantile = float(np.percentile(clean_returns, tail_pct))
        hist_var_pct = max(0.0, -hist_quantile * sqrt_t)
        historical_var[label] = {
            "pct": round(hist_var_pct * 100.0, 4),
            "amount": round(hist_var_pct * portfolio_value, 2),
        }

        z_score = float(norm.ppf(conf))
        param_var_pct = max(0.0, -(mean_daily * holding_period_days) + z_score * std_daily * sqrt_t)
        parametric_var[label] = {
            "pct": round(param_var_pct * 100.0, 4),
            "amount": round(param_var_pct * portfolio_value, 2),
        }

        tail_losses = clean_returns[clean_returns <= hist_quantile]
        es_pct = max(0.0, -float(tail_losses.mean()) * sqrt_t) if not tail_losses.empty else hist_var_pct
        expected_shortfall[label] = {
            "pct": round(es_pct * 100.0, 4),
            "amount": round(es_pct * portfolio_value, 2),
        }

    es975_quantile = float(np.percentile(clean_returns, 2.5))
    es975_tail = clean_returns[clean_returns <= es975_quantile]
    es975_pct = max(0.0, -float(es975_tail.mean()) * sqrt_t) if not es975_tail.empty else 0.0
    expected_shortfall["97.5%"] = {
        "pct": round(es975_pct * 100.0, 4),
        "amount": round(es975_pct * portfolio_value, 2),
    }

    cumulative = (1.0 + clean_returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1.0
    max_drawdown_pct = abs(float(drawdown.min())) * 100.0

    ann_return = mean_daily * TRADING_DAYS_PER_YEAR
    ann_vol = std_daily * float(np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

    hist_99 = historical_var.get("99%", {}).get("pct", 0.0)
    param_99 = parametric_var.get("99%", {}).get("pct", 0.0)
    denom = max(hist_99, param_99, 1e-9)
    divergence_pct = abs(hist_99 - param_99) / denom * 100.0

    hist_95 = historical_var.get("95%", {}).get("pct", 0.0)
    policy_checks = {
        "var_95_soft_limit_pct": 1.50,
        "var_95_breached": hist_95 > 1.50,
        "var_99_hard_limit_pct": 2.50,
        "var_99_breached": max(hist_99, param_99) > 2.50,
        "method_divergence_pct": round(divergence_pct, 2),
        "divergence_review_required": divergence_pct > 25.0,
    }

    return {
        "portfolio_value": round(portfolio_value, 2),
        "observations": int(len(clean_returns)),
        "holding_period_days": holding_period_days,
        "historical_var": historical_var,
        "parametric_var": parametric_var,
        "expected_shortfall": expected_shortfall,
        "summary_stats": {
            "daily_mean_return_pct": round(mean_daily * 100.0, 4),
            "daily_volatility_pct": round(std_daily * 100.0, 4),
            "annualized_return_pct": round(ann_return * 100.0, 2),
            "annualized_volatility_pct": round(ann_vol * 100.0, 2),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "skewness": round(float(clean_returns.skew()), 3),
            "excess_kurtosis": round(float(clean_returns.kurtosis()), 3),
        },
        "policy_checks": policy_checks,
    }


def calculate_portfolio_var(
    portfolio_value: float = DEFAULT_PORTFOLIO_VALUE,
    holding_period_days: int = 1,
    weights: dict[str, float] | None = None,
    csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load portfolio price history and compute full VaR and risk statistics."""
    prices = load_portfolio_prices(csv_path)
    asset_returns = compute_asset_returns(prices)
    aligned_weights = normalize_weights(list(asset_returns.columns), weights)
    portfolio_returns = compute_portfolio_returns(asset_returns, aligned_weights)

    metrics = calculate_var_metrics(
        portfolio_returns=portfolio_returns,
        portfolio_value=portfolio_value,
        holding_period_days=holding_period_days,
    )
    asset_vols = asset_returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    metrics["weights"] = {k: round(v, 4) for k, v in aligned_weights.items()}
    metrics["asset_annualized_volatility_pct"] = {k: round(float(v), 2) for k, v in asset_vols.items()}
    metrics["correlation_matrix"] = asset_returns.corr().round(3).to_dict()
    return metrics


def calculate_black_scholes_greeks(
    spot: float,
    strike: float,
    time_to_maturity: float,
    risk_free_rate: float,
    volatility: float,
    option_type: Literal["call", "put"] = "call",
    dividend_yield: float = 0.0,
    contracts: int = 1,
    contract_multiplier: int = 100,
) -> dict[str, Any]:
    """Compute Black-Scholes option price and analytical Greeks (Delta, Gamma, Vega, Theta, Rho)."""
    if spot <= 0 or strike <= 0:
        raise ValueError("Spot and strike prices must be strictly positive.")
    if time_to_maturity <= 0:
        raise ValueError("Time to maturity (in years) must be strictly positive.")
    if volatility <= 0:
        raise ValueError("Implied volatility must be strictly positive.")
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    sqrt_t = float(np.sqrt(time_to_maturity))
    d1 = (
        np.log(spot / strike)
        + (risk_free_rate - dividend_yield + 0.5 * volatility**2) * time_to_maturity
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t

    disc_q = float(np.exp(-dividend_yield * time_to_maturity))
    disc_r = float(np.exp(-risk_free_rate * time_to_maturity))
    pdf_d1 = float(norm.pdf(d1))

    if opt == "call":
        cdf_d1 = float(norm.cdf(d1))
        cdf_d2 = float(norm.cdf(d2))
        price = spot * disc_q * cdf_d1 - strike * disc_r * cdf_d2
        delta = disc_q * cdf_d1
        theta_annual = (
            -(spot * disc_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
            - risk_free_rate * strike * disc_r * cdf_d2
            + dividend_yield * spot * disc_q * cdf_d1
        )
        rho_per_1pct = (strike * time_to_maturity * disc_r * cdf_d2) * 0.01
    else:
        cdf_neg_d1 = float(norm.cdf(-d1))
        cdf_neg_d2 = float(norm.cdf(-d2))
        price = strike * disc_r * cdf_neg_d2 - spot * disc_q * cdf_neg_d1
        delta = disc_q * (float(norm.cdf(d1)) - 1.0)
        theta_annual = (
            -(spot * disc_q * pdf_d1 * volatility) / (2.0 * sqrt_t)
            + risk_free_rate * strike * disc_r * cdf_neg_d2
            - dividend_yield * spot * disc_q * cdf_neg_d1
        )
        rho_per_1pct = (-strike * time_to_maturity * disc_r * cdf_neg_d2) * 0.01

    gamma = (disc_q * pdf_d1) / (spot * volatility * sqrt_t)
    vega_per_1pct = (spot * disc_q * pdf_d1 * sqrt_t) * 0.01
    theta_daily = theta_annual / 365.0

    position_units = contracts * contract_multiplier

    return {
        "inputs": {
            "option_type": opt,
            "spot": round(spot, 4),
            "strike": round(strike, 4),
            "time_to_maturity_years": round(time_to_maturity, 4),
            "risk_free_rate": round(risk_free_rate, 6),
            "volatility": round(volatility, 6),
            "dividend_yield": round(dividend_yield, 6),
            "contracts": contracts,
            "contract_multiplier": contract_multiplier,
        },
        "option_price_per_share": round(float(price), 4),
        "position_market_value": round(float(price * position_units), 2),
        "greeks_per_share": {
            "delta": round(float(delta), 6),
            "gamma": round(float(gamma), 6),
            "vega_per_1pct": round(float(vega_per_1pct), 6),
            "theta_daily": round(float(theta_daily), 6),
            "theta_annual": round(float(theta_annual), 6),
            "rho_per_1pct": round(float(rho_per_1pct), 6),
        },
        "position_greeks": {
            "dollar_delta": round(float(delta * spot * position_units), 2),
            "dollar_gamma_1pct": round(float(0.5 * gamma * (0.01 * spot) ** 2 * position_units * 2.0), 2),
            "dollar_vega_1pct": round(float(vega_per_1pct * position_units), 2),
            "daily_theta_bleed": round(float(theta_daily * position_units), 2),
            "dollar_rho_1pct": round(float(rho_per_1pct * position_units), 2),
        },
    }


def calculate_option_book_greeks(
    positions: tuple[OptionPosition, ...] = DEFAULT_OPTION_BOOK,
    latest_prices: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Aggregate Black-Scholes valuation and Greeks across the portfolio options overlay."""
    details: list[dict[str, Any]] = []
    totals = {
        "market_value": 0.0,
        "dollar_delta": 0.0,
        "dollar_gamma_1pct": 0.0,
        "dollar_vega_1pct": 0.0,
        "daily_theta_bleed": 0.0,
        "dollar_rho_1pct": 0.0,
    }

    for pos in positions:
        spot = latest_prices.get(pos.underlying, pos.spot) if latest_prices else pos.spot
        res = calculate_black_scholes_greeks(
            spot=spot,
            strike=pos.strike,
            time_to_maturity=pos.time_to_maturity,
            risk_free_rate=pos.risk_free_rate,
            volatility=pos.volatility,
            option_type=pos.option_type,
            dividend_yield=pos.dividend_yield,
            contracts=pos.contracts,
            contract_multiplier=pos.contract_multiplier,
        )
        res["position_name"] = pos.name
        res["underlying"] = pos.underlying
        details.append(res)

        totals["market_value"] += res["position_market_value"]
        for key in (
            "dollar_delta",
            "dollar_gamma_1pct",
            "dollar_vega_1pct",
            "daily_theta_bleed",
            "dollar_rho_1pct",
        ):
            totals[key] += res["position_greeks"][key]

    return {
        "positions": details,
        "aggregate": {k: round(v, 2) for k, v in totals.items()},
    }


def run_stress_test(
    equity_shock_pct: float = -0.15,
    rate_shock_bps: float = 200.0,
    vol_multiplier: float = 2.0,
    portfolio_value: float = DEFAULT_PORTFOLIO_VALUE,
    weights: dict[str, float] | None = None,
    include_options: bool = True,
    csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Simulate portfolio P&L impact under equity, interest rate, and volatility shocks."""
    if portfolio_value <= 0:
        raise ValueError("Portfolio value must be strictly positive.")
    if vol_multiplier <= 0:
        raise ValueError("Volatility multiplier must be strictly positive.")

    prices = load_portfolio_prices(csv_path)
    latest_prices = {col: float(prices[col].iloc[-1]) for col in prices.columns}
    aligned_weights = normalize_weights(list(prices.columns), weights)
    dy = rate_shock_bps / 10_000.0
    vol_delta_ratio = vol_multiplier - 1.0

    asset_impacts: list[dict[str, Any]] = []
    total_asset_pnl = 0.0
    equity_component_pnl = 0.0
    rate_component_pnl = 0.0
    vol_component_pnl = 0.0

    for ticker, weight in aligned_weights.items():
        profile = DEFAULT_ASSET_PROFILES.get(
            ticker,
            AssetProfile(ticker, "Other", weight, 1.0, 0.0, 0.0, -0.01),
        )
        notional = portfolio_value * weight

        eq_return = profile.equity_beta * equity_shock_pct
        if equity_shock_pct < -0.05 and profile.equity_beta > 1.0:
            eq_return -= 0.12 * (profile.equity_beta - 1.0) * abs(equity_shock_pct)

        rate_return = -profile.modified_duration * dy + 0.5 * profile.convexity * (dy**2)
        vol_return = profile.vol_sensitivity * vol_delta_ratio

        total_return = max(-0.99, eq_return + rate_return + vol_return)
        eq_pnl = notional * eq_return
        rt_pnl = notional * rate_return
        vl_pnl = notional * vol_return
        asset_pnl = notional * total_return

        total_asset_pnl += asset_pnl
        equity_component_pnl += eq_pnl
        rate_component_pnl += rt_pnl
        vol_component_pnl += vl_pnl

        asset_impacts.append(
            {
                "ticker": ticker,
                "asset_class": profile.asset_class,
                "weight_pct": round(weight * 100.0, 2),
                "notional": round(notional, 2),
                "equity_pnl": round(eq_pnl, 2),
                "rate_pnl": round(rt_pnl, 2),
                "vol_pnl": round(vl_pnl, 2),
                "total_pnl": round(asset_pnl, 2),
                "shock_return_pct": round(total_return * 100.0, 2),
            }
        )

    option_pnl = 0.0
    option_details: list[dict[str, Any]] = []
    if include_options:
        for pos in DEFAULT_OPTION_BOOK:
            base_spot = latest_prices.get(pos.underlying, pos.spot)
            base_res = calculate_black_scholes_greeks(
                spot=base_spot,
                strike=pos.strike,
                time_to_maturity=pos.time_to_maturity,
                risk_free_rate=pos.risk_free_rate,
                volatility=pos.volatility,
                option_type=pos.option_type,
                dividend_yield=pos.dividend_yield,
                contracts=pos.contracts,
                contract_multiplier=pos.contract_multiplier,
            )
            beta = DEFAULT_ASSET_PROFILES.get(
                pos.underlying, AssetProfile(pos.underlying, "Equity", 0.0, 1.0, 0.0, 0.0, 0.0)
            ).equity_beta
            shocked_spot = max(0.01, base_spot * (1.0 + beta * equity_shock_pct))
            shocked_rate = max(0.0, pos.risk_free_rate + dy)
            shocked_vol = max(0.01, pos.volatility * vol_multiplier)

            shocked_res = calculate_black_scholes_greeks(
                spot=shocked_spot,
                strike=pos.strike,
                time_to_maturity=pos.time_to_maturity,
                risk_free_rate=shocked_rate,
                volatility=shocked_vol,
                option_type=pos.option_type,
                dividend_yield=pos.dividend_yield,
                contracts=pos.contracts,
                contract_multiplier=pos.contract_multiplier,
            )
            pos_pnl = shocked_res["position_market_value"] - base_res["position_market_value"]
            option_pnl += pos_pnl
            option_details.append(
                {
                    "position_name": pos.name,
                    "underlying": pos.underlying,
                    "base_value": base_res["position_market_value"],
                    "shocked_value": shocked_res["position_market_value"],
                    "pnl": round(pos_pnl, 2),
                }
            )

    total_pnl = total_asset_pnl + option_pnl
    total_pnl_pct = (total_pnl / portfolio_value) * 100.0
    post_shock_nav = portfolio_value + total_pnl

    breaches: list[str] = []
    if equity_shock_pct <= -0.15 and rate_shock_bps >= 200 and vol_multiplier >= 2.0:
        if total_pnl_pct < -15.0:
            breaches.append("Combined Stagflation Shock limit (-15.0% NAV) breached")
    elif equity_shock_pct <= -0.15 and total_pnl_pct < -10.0:
        breaches.append("Severe Equity Shock limit (-10.0% NAV) breached")
    elif rate_shock_bps >= 200 and total_pnl_pct < -6.5:
        breaches.append("Parallel Rate Spike limit (-6.5% NAV) breached")
    elif vol_multiplier >= 2.0 and total_pnl_pct < -5.0:
        breaches.append("Volatility Surge limit (-5.0% NAV) breached")

    return {
        "scenario": {
            "equity_shock_pct": round(equity_shock_pct * 100.0, 2),
            "rate_shock_bps": round(rate_shock_bps, 1),
            "vol_multiplier": round(vol_multiplier, 2),
            "include_options": include_options,
        },
        "portfolio_value": round(portfolio_value, 2),
        "post_shock_nav": round(post_shock_nav, 2),
        "total_pnl": round(total_pnl, 2),
        "total_pnl_pct": round(total_pnl_pct, 2),
        "factor_attribution": {
            "equity_factor_pnl": round(equity_component_pnl, 2),
            "rate_duration_pnl": round(rate_component_pnl, 2),
            "volatility_spread_pnl": round(vol_component_pnl, 2),
            "options_overlay_pnl": round(option_pnl, 2),
        },
        "asset_impacts": asset_impacts,
        "option_impacts": option_details,
        "policy_breaches": breaches,
    }


def run_standard_stress_suite(
    portfolio_value: float = DEFAULT_PORTFOLIO_VALUE,
    weights: dict[str, float] | None = None,
    include_options: bool = True,
    csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all standard institutional market stress scenarios."""
    scenarios = {
        "Equity Market Crash (-15%)": (-0.15, 0.0, 1.0),
        "Interest Rate Spike (+200 bps)": (0.0, 200.0, 1.0),
        "Volatility Surge (2.0x Vol)": (0.0, 0.0, 2.0),
        "Combined Stagflation Shock (-15% Eq, +200 bps, 2x Vol)": (-0.15, 200.0, 2.0),
    }
    results = {
        name: run_stress_test(
            equity_shock_pct=eq,
            rate_shock_bps=rt,
            vol_multiplier=vol,
            portfolio_value=portfolio_value,
            weights=weights,
            include_options=include_options,
            csv_path=csv_path,
        )
        for name, (eq, rt, vol) in scenarios.items()
    }
    return {"portfolio_value": round(portfolio_value, 2), "scenarios": results}


def get_portfolio_snapshot(
    portfolio_value: float = DEFAULT_PORTFOLIO_VALUE,
    csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return latest prices, cumulative performance series, VaR, and option book Greeks."""
    prices = load_portfolio_prices(csv_path)
    asset_returns = compute_asset_returns(prices)
    portfolio_returns = compute_portfolio_returns(asset_returns)
    latest_prices = {col: round(float(prices[col].iloc[-1]), 2) for col in prices.columns}

    var_metrics = calculate_var_metrics(portfolio_returns, portfolio_value=portfolio_value)
    option_book = calculate_option_book_greeks(latest_prices=latest_prices)

    positions = [
        {
            **asdict(DEFAULT_ASSET_PROFILES[col]),
            "latest_price": latest_prices[col],
            "notional": round(portfolio_value * DEFAULT_ASSET_PROFILES[col].weight, 2),
        }
        for col in prices.columns
        if col in DEFAULT_ASSET_PROFILES
    ]

    cumulative_nav = (1.0 + portfolio_returns).cumprod() * portfolio_value
    history = [
        {"date": idx.strftime("%Y-%m-%d"), "nav": round(float(val), 2), "daily_return_pct": round(float(ret * 100.0), 4)}
        for idx, val, ret in zip(cumulative_nav.index, cumulative_nav.values, portfolio_returns.values)
    ]

    return {
        "portfolio_value": round(portfolio_value, 2),
        "as_of_date": prices.index[-1].strftime("%Y-%m-%d"),
        "positions": positions,
        "var_metrics": var_metrics,
        "option_book": option_book,
        "history": history,
    }


async def acalculate_portfolio_var(
    portfolio_value: float = DEFAULT_PORTFOLIO_VALUE,
    holding_period_days: int = 1,
    weights: dict[str, float] | None = None,
    csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Asynchronously compute portfolio VaR and risk statistics."""
    return await asyncio.to_thread(
        calculate_portfolio_var,
        portfolio_value,
        holding_period_days,
        weights,
        csv_path,
    )


async def acalculate_black_scholes_greeks(
    spot: float,
    strike: float,
    time_to_maturity: float,
    risk_free_rate: float,
    volatility: float,
    option_type: Literal["call", "put"] = "call",
    dividend_yield: float = 0.0,
    contracts: int = 1,
    contract_multiplier: int = 100,
) -> dict[str, Any]:
    """Asynchronously compute Black-Scholes price and Greeks."""
    return await asyncio.to_thread(
        calculate_black_scholes_greeks,
        spot,
        strike,
        time_to_maturity,
        risk_free_rate,
        volatility,
        option_type,
        dividend_yield,
        contracts,
        contract_multiplier,
    )


async def arun_stress_test(
    equity_shock_pct: float = -0.15,
    rate_shock_bps: float = 200.0,
    vol_multiplier: float = 2.0,
    portfolio_value: float = DEFAULT_PORTFOLIO_VALUE,
    weights: dict[str, float] | None = None,
    include_options: bool = True,
    csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Asynchronously run a single market stress test scenario."""
    return await asyncio.to_thread(
        run_stress_test,
        equity_shock_pct,
        rate_shock_bps,
        vol_multiplier,
        portfolio_value,
        weights,
        include_options,
        csv_path,
    )


async def arun_standard_stress_suite(
    portfolio_value: float = DEFAULT_PORTFOLIO_VALUE,
    weights: dict[str, float] | None = None,
    include_options: bool = True,
    csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Asynchronously run the full institutional stress-test suite."""
    return await asyncio.to_thread(
        run_standard_stress_suite,
        portfolio_value,
        weights,
        include_options,
        csv_path,
    )
