"""Financial Analytics CCA — Roll 29
Student: Kshitij Hemanth | USN: 1BY23CB029
Reproducible Python workflow for the assigned equity basket, NIFTY 50 and ETH-USD.
Run: pip install -r requirements.txt && python FA_CCA_Roll29_Analysis.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm

OUT = Path("roll29_outputs")
OUT.mkdir(exist_ok=True)
START, END = "2022-11-01", "2025-11-01"  # end is exclusive; includes 31 Oct 2025
TICKERS = {
    "ADANIPORTS.NS":"ADANIPORTS", "TECHM.NS":"TECHM",
    "SIEMENS.NS":"SIEMENS", "TCS.NS":"TCS", "MARUTI.NS":"MARUTI",
    "^NSEI":"NSEI", "ETH-USD":"ETH_USD"
}
ASSETS = ["ADANIPORTS","TECHM","SIEMENS","TCS","MARUTI"]
RF, POSITION, VAR_CONFIDENCE, HORIZON = 0.069, 1_000_000, 0.95, 10
TRADING_DAYS, WEIGHT_CAP, N_PORTFOLIOS = 252, 0.50, 50_000

def download_prices():
    frames=[]
    for yahoo_ticker,label in TICKERS.items():
        raw=yf.download(yahoo_ticker,start=START,end=END,auto_adjust=True,
                        progress=False,threads=False)
        if raw.empty:
            raise RuntimeError(f"No data returned for {yahoo_ticker}; retry or check ticker availability.")
        if isinstance(raw.columns,pd.MultiIndex):
            raw.columns=raw.columns.get_level_values(0)
        raw=raw.reset_index()
        date_col="Date" if "Date" in raw.columns else raw.columns[0]
        needed=["Open","High","Low","Close","Volume"]
        for col in needed:
            if col not in raw.columns: raw[col]=np.nan
        out=raw[[date_col]+needed].copy()
        out.columns=["trade_date","open","high","low","close","volume"]
        out["trade_date"]=pd.to_datetime(out["trade_date"]).dt.date
        out.insert(0,"ticker",label)
        frames.append(out.dropna(subset=["close"]))
        print(label,len(out),"rows")
    prices=pd.concat(frames,ignore_index=True)
    prices=prices.drop_duplicates(["ticker","trade_date"],keep="last")
    prices=prices.sort_values(["ticker","trade_date"])
    prices.to_csv("all_prices.csv",index=False)
    return prices

def prepare_returns(prices):
    panel=prices.pivot(index="trade_date",columns="ticker",values="close").sort_index()
    panel.index=pd.to_datetime(panel.index)
    if "NSEI" not in panel or panel["NSEI"].notna().sum()==0:
        raise RuntimeError("NIFTY 50 benchmark (NSEI) is missing.")
    calendar=panel.index[panel["NSEI"].notna()]
    required=ASSETS+["NSEI","ETH_USD"]
    missing=[x for x in required if x not in panel.columns]
    if missing: raise RuntimeError(f"Missing instruments: {missing}")
    aligned=panel.reindex(calendar)[required].ffill()
    returns=np.log(aligned/aligned.shift(1))
    stock_returns=returns[ASSETS].dropna()
    aligned.to_csv(OUT/"aligned_close_prices.csv")
    returns.to_csv(OUT/"daily_log_returns.csv")
    return aligned,returns,stock_returns

def descriptive_stats(stock_returns,returns):
    stats=pd.DataFrame({
        "observations":stock_returns.count(),
        "mean_daily_return":stock_returns.mean(),
        "median_daily_return":stock_returns.median(),
        "daily_volatility":stock_returns.std(),
        "skewness":stock_returns.skew(),
        "excess_kurtosis":stock_returns.kurt()
    })
    stats.to_csv(OUT/"descriptive_statistics.csv")
    corr=stock_returns.corr()
    corr.to_csv(OUT/"stock_return_correlation.csv")
    return stats,corr

def risk_metrics(stock_returns,returns):
    rows=[]
    z=norm.ppf(VAR_CONFIDENCE)
    for ticker in ASSETS:
        r=stock_returns[ticker].dropna()
        mu,sigma=r.mean(),r.std()
        downside=np.sqrt(np.mean(np.minimum(r,0)**2))
        hist_1d=-r.quantile(1-VAR_CONFIDENCE)*POSITION
        param_1d=(z*sigma-mu)*POSITION
        rows.append({
            "ticker":ticker,
            "daily_volatility_pct":sigma*100,
            "annualized_volatility_pct":sigma*np.sqrt(TRADING_DAYS)*100,
            "annualized_mean_log_return_pct":mu*TRADING_DAYS*100,
            "historical_var_1d_inr":hist_1d,
            "historical_var_10d_sqrt_time_inr":hist_1d*np.sqrt(HORIZON),
            "parametric_var_1d_inr":param_1d,
            "parametric_var_10d_sqrt_time_inr":param_1d*np.sqrt(HORIZON),
            "sharpe_ratio":((mu*TRADING_DAYS)-RF)/(sigma*np.sqrt(TRADING_DAYS)),
            "sortino_ratio":((mu*TRADING_DAYS)-RF)/(downside*np.sqrt(TRADING_DAYS)) if downside else np.nan
        })
    risk=pd.DataFrame(rows).set_index("ticker")
    risk.to_csv(OUT/"risk_metrics.csv")
    # Credit loss parameters from the CCA brief
    credit=pd.DataFrame([{"PD":.05,"LGD":.40,"EAD_INR":POSITION,
                          "EXPECTED_LOSS_INR":.05*.40*POSITION,
                          "STRESSED_PD":.15,"STRESSED_EXPECTED_LOSS_INR":.15*.40*POSITION}])
    credit.to_csv(OUT/"credit_expected_loss.csv",index=False)
    return risk,credit

def beta_drawdown_anomalies(aligned,returns):
    rows=[]
    market=returns["NSEI"]
    for ticker in ASSETS:
        pair=pd.concat([returns[ticker],market],axis=1).dropna()
        beta=pair.iloc[:,0].cov(pair.iloc[:,1])/pair.iloc[:,1].var()
        close=aligned[ticker].dropna()
        dd=(close/close.cummax()-1)*100
        r=returns[ticker].dropna()
        z=(r-r.mean())/r.std()
        rows.append({"ticker":ticker,"beta_vs_nifty":beta,
                     "maximum_drawdown_pct":dd.min(),
                     "three_sigma_anomaly_days":int((z.abs()>3).sum())})
    result=pd.DataFrame(rows).set_index("ticker")
    result.to_csv(OUT/"beta_drawdown_anomalies.csv")
    rolling=pd.concat([returns[ASSETS],market.rename("NSEI")],axis=1)
    roll_corr=pd.DataFrame({t:rolling[t].rolling(30).corr(rolling["NSEI"]) for t in ASSETS})
    roll_corr.to_csv(OUT/"rolling_30d_correlation_nifty.csv")
    crypto=pd.DataFrame({
        "daily_volatility":returns[ASSETS+["ETH_USD"]].std(),
        "annualized_volatility":returns[ASSETS+["ETH_USD"]].std()*np.sqrt(TRADING_DAYS),
        "excess_kurtosis":returns[ASSETS+["ETH_USD"]].kurt()
    })
    crypto.to_csv(OUT/"crypto_vs_stocks.csv")
    return result,roll_corr,crypto

def optimize_portfolios(stock_returns):
    mu=stock_returns.mean()*TRADING_DAYS
    cov=stock_returns.cov()*TRADING_DAYS
    rng=np.random.default_rng(29)
    accepted=[]
    while len(accepted)<N_PORTFOLIOS:
        batch=rng.dirichlet(np.ones(len(ASSETS)),size=20_000)
        accepted.extend(batch[(batch<=WEIGHT_CAP+1e-12).all(axis=1)].tolist())
    weights=np.asarray(accepted[:N_PORTFOLIOS])
    port_ret=weights@mu.values
    port_vol=np.sqrt(np.einsum("ij,jk,ik->i",weights,cov.values,weights))
    sharpe=(port_ret-RF)/port_vol
    min_i,max_i=int(np.argmin(port_vol)),int(np.argmax(sharpe))
    rows=[]
    for label,i in [("Minimum variance",min_i),("Maximum Sharpe",max_i)]:
        rows.append({"portfolio":label,**{ASSETS[j]:weights[i,j] for j in range(len(ASSETS))},
                     "annualized_return":port_ret[i],"annualized_volatility":port_vol[i],
                     "sharpe_ratio":sharpe[i]})
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"portfolio_optimization.csv",index=False)
    return weights,port_ret,port_vol,sharpe,result

def save_charts(aligned,stock_returns,risk,betad,roll_corr,crypto,weights,port_ret,port_vol,sharpe,portfolio):
    # Base-100 prices
    normed=aligned[ASSETS].div(aligned[ASSETS].iloc[0]).mul(100)
    ax=normed.plot(figsize=(12,6),title="Roll 29 — Five-stock normalized performance (Base = 100)")
    ax.set_ylabel("Indexed price"); ax.grid(alpha=.25); plt.tight_layout()
    plt.savefig(OUT/"normalized_prices.png",dpi=300); plt.close()
    # Correlation heatmap
    import seaborn as sns
    plt.figure(figsize=(8,6)); sns.heatmap(stock_returns.corr(),annot=True,cmap="coolwarm",center=0,vmin=-1,vmax=1,fmt=".2f")
    plt.title("Roll 29 — Daily stock-return correlation"); plt.tight_layout()
    plt.savefig(OUT/"correlation_heatmap.png",dpi=300); plt.close()
    # Annual volatility
    risk["annualized_volatility_pct"].sort_values().plot(kind="bar",figsize=(9,5),title="Annualized stock volatility")
    plt.ylabel("Volatility (%)"); plt.grid(axis="y",alpha=.25); plt.tight_layout()
    plt.savefig(OUT/"annualized_volatility.png",dpi=300); plt.close()
    # Sharpe and Sortino
    risk[["sharpe_ratio","sortino_ratio"]].plot(kind="bar",figsize=(9,5),title="Sharpe versus Sortino ratios")
    plt.ylabel("Ratio"); plt.grid(axis="y",alpha=.25); plt.tight_layout()
    plt.savefig(OUT/"sharpe_sortino.png",dpi=300); plt.close()
    # Beta
    betad["beta_vs_nifty"].sort_values().plot(kind="bar",figsize=(9,5),title="Beta versus NIFTY 50")
    plt.axhline(1,linestyle="--",label="Market beta = 1"); plt.ylabel("Beta"); plt.legend()
    plt.grid(axis="y",alpha=.25); plt.tight_layout(); plt.savefig(OUT/"beta_vs_nifty.png",dpi=300); plt.close()
    # Drawdown magnitude
    betad["maximum_drawdown_pct"].abs().sort_values().plot(kind="bar",figsize=(9,5),title="Maximum drawdown magnitude")
    plt.ylabel("Peak-to-trough fall (%)"); plt.grid(axis="y",alpha=.25); plt.tight_layout()
    plt.savefig(OUT/"maximum_drawdown.png",dpi=300); plt.close()
    # Rolling correlation
    roll_corr.plot(figsize=(12,5),title="30-observation rolling correlation with NIFTY 50")
    plt.axhline(0,linestyle="--",linewidth=1); plt.ylabel("Correlation"); plt.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(OUT/"rolling_correlation_nifty.png",dpi=300); plt.close()
    # Crypto vs equity volatility
    crypto["daily_volatility"].sort_values().plot(kind="bar",figsize=(9,5),title="Crypto versus stock daily volatility")
    plt.ylabel("Daily standard deviation"); plt.grid(axis="y",alpha=.25); plt.tight_layout()
    plt.savefig(OUT/"crypto_vs_stock_volatility.png",dpi=300); plt.close()
    # Efficient frontier
    plt.figure(figsize=(10,6)); plt.scatter(port_vol*100,port_ret*100,c=sharpe,s=5,alpha=.25)
    for label,i in [("Minimum variance",int(np.argmin(port_vol))),("Maximum Sharpe",int(np.argmax(sharpe)))]:
        plt.scatter(port_vol[i]*100,port_ret[i]*100,s=160,marker="*",label=label)
        plt.annotate(label,(port_vol[i]*100,port_ret[i]*100),xytext=(8,8),textcoords="offset points")
    plt.xlabel("Annualized volatility (%)"); plt.ylabel("Annualized return (%)")
    plt.title("Roll 29 — Long-only simulated efficient frontier"); plt.legend(); plt.grid(alpha=.2)
    plt.tight_layout(); plt.savefig(OUT/"efficient_frontier.png",dpi=300); plt.close()
    # Portfolio weights
    portfolio.set_index("portfolio")[ASSETS].T.plot(kind="bar",figsize=(10,5),title="Optimized portfolio allocation")
    plt.ylabel("Weight"); plt.grid(axis="y",alpha=.25); plt.tight_layout()
    plt.savefig(OUT/"portfolio_allocation.png",dpi=300); plt.close()

def main():
    prices=download_prices()
    aligned,returns,stock_returns=prepare_returns(prices)
    stats,corr=descriptive_stats(stock_returns,returns)
    risk,credit=risk_metrics(stock_returns,returns)
    betad,roll_corr,crypto=beta_drawdown_anomalies(aligned,returns)
    weights,port_ret,port_vol,sharpe,portfolio=optimize_portfolios(stock_returns)
    save_charts(aligned,stock_returns,risk,betad,roll_corr,crypto,weights,port_ret,port_vol,sharpe,portfolio)
    print("\nDescriptive statistics\n",stats.round(5))
    print("\nRisk metrics\n",risk.round(4))
    print("\nBeta, drawdown and anomaly counts\n",betad.round(4))
    print("\nPortfolio optimization\n",portfolio.round(4))
    print("\nCredit expected loss\n",credit)
    print(f"\nCompleted. Outputs are saved in: {OUT.resolve()}")

if __name__=="__main__":
    main()
