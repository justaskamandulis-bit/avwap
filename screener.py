import os
os.makedirs("site", exist_ok=True)
TOLERANCE = 0.0025      # 0.25 % paklaida; 0 = tik tikslus palietimas
MIN_BARS = 5            # mažiausiai žvakių po inkaro
USE_EARNINGS = True     # pelno ataskaitų inkaras (lėtesnis)
# Rinkos įvykiai, bendri visoms akcijoms: {"pavadinimas": "YYYY-MM-DD"}
CUSTOM_EVENTS = {}      # pvz. {"FOMC": "2026-09-16"} (datą pasitikrinkite)

import io, requests, numpy as np, pandas as pd, yfinance as yf
from concurrent.futures import ThreadPoolExecutor

html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                    headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
tickers = [s.replace(".", "-") for s in pd.read_html(io.StringIO(html))[0]["Symbol"]]

raw = yf.download(tickers, period="2y", interval="1d", auto_adjust=False,
                  group_by="ticker", threads=True, progress=False)
# tik užsidariusios žvakės (Niujorko laikas)
ny = pd.Timestamp.now(tz="America/New_York")
last_closed = ny.tz_localize(None).normalize()
if ny.hour * 60 + ny.minute < 16 * 60 + 15:
    last_closed -= pd.Timedelta(days=1)
raw = raw.loc[raw.index <= last_closed]

prices = {}
for t in tickers:
    if t in raw.columns.get_level_values(0):
        d = raw[t].dropna(subset=["High", "Low", "Close", "Volume"])
        if len(d) > 60:
            prices[t] = d
print(f"Duomenys gauti: {len(prices)} iš {len(tickers)}")
if len(prices) < 0.8 * len(tickers):
    raise SystemExit("Per mažai duomenų, senas puslapis paliekamas")

def earnings_anchor(t):
    try:
        e = yf.Ticker(t).get_earnings_dates(limit=8)
        now = pd.Timestamp.now(tz=e.index.tz)
        last = e.index[e.index <= now].max()
        day = last.tz_localize(None).normalize()
        if last.hour >= 16:            # po uždarymo -> reakcija kitą dieną
            day += pd.Timedelta(days=1)
        return t, day
    except Exception:
        return t, None

earnings = {}
if USE_EARNINGS:
    with ThreadPoolExecutor(4) as ex:
        earnings = dict(ex.map(earnings_anchor, prices))
    print("Nepavyko gauti ataskaitos datos:", sum(v is None for v in earnings.values()))

def anchors(t, d):
    year = d.iloc[-252:]
    gap = (year["Open"] / d["Close"].shift(1).loc[year.index] - 1).abs()
    a = {
        "52w max": year["High"].idxmax(),
        "52w min": year["Low"].idxmin(),
        "Max apimtis": year["Volume"].idxmax(),
        "Didž. gap": gap.idxmax(),
        "Metų pradžia": d.index[d.index.year == d.index[-1].year][0],
    }
    if earnings.get(t) is not None:
        a["Ataskaita"] = earnings[t]
    for name, date in CUSTOM_EVENTS.items():
        a[name] = pd.Timestamp(date)
    return a

def avwap(d, start):
    x = d.loc[start:]
    tp = (x["High"] + x["Low"] + x["Close"]) / 3
    return (tp * x["Volume"]).cumsum() / x["Volume"].cumsum()

def screen(prices):
    rows = []
    for t, d in prices.items():
        if d.index[-1] != max_date:
            continue
        bar, prev = d.iloc[-1], d.iloc[-2]
        for name, start in anchors(t, d).items():
            v = avwap(d, start)
            if len(v) <= MIN_BARS:
                continue
            line = v.iloc[-1]
            if bar["Low"] <= line * (1 + TOLERANCE) and bar["High"] >= line * (1 - TOLERANCE):
                side = "Palaikymas (iš viršaus)" if prev["Close"] > v.iloc[-2] else "Pasipriešinimas (iš apačios)"
                rows.append({"Ticker": t, "Inkaras": name,
                             "Inkaro data": v.index[0].date(),
                             "Testas": side, "AVWAP": round(line, 2),
                             "Close": round(bar["Close"], 2),
                             "Atstumas %": round((bar["Close"] / line - 1) * 100, 2)})
    res = pd.DataFrame(rows)
    if len(res):
        res["Sutapimai"] = res.groupby("Ticker")["Ticker"].transform("size")
        res = res.sort_values(["Sutapimai", "Ticker"], ascending=[False, True]).reset_index(drop=True)
    return res

max_date = max(d.index[-1] for d in prices.values())
result = screen(prices)
print("Žvakės data:", max_date.date(), "| palietimų:", len(result))
result.to_csv("site/avwap_signalai.csv", index=False)

MIN_LINES = 3        # skirtingų datų AVWAP linijų
ZONE = 0.01          # zonos plotis (1 %)

def clusters(res):
    rows = []
    cols = ["Ticker", "Linijos", "Zona nuo", "Zona iki", "Close", "Padėtis"]
    if len(res):
        for t, g in res.groupby("Ticker"):
            g = g.drop_duplicates("Inkaro data").sort_values("AVWAP")
            v = g["AVWAP"].tolist()
            best = []
            for i in range(len(v)):
                w = [x for x in v[i:] if x <= v[i] * (1 + ZONE)]
                if len(w) > len(best):
                    best = w
            if len(best) >= MIN_LINES:
                close = g["Close"].iloc[0]
                pos = "Virš zonos" if close > best[-1] else "Žemiau zonos" if close < best[0] else "Zonoje"
                rows.append([t, len(best), best[0], best[-1], close, pos])
    return pd.DataFrame(rows, columns=cols).sort_values(["Linijos", "Ticker"], ascending=[False, True]).reset_index(drop=True)

zones = clusters(result)
print("Akcijų su susitelkusiomis linijomis:", len(zones))
zones.to_csv("site/avwap_zonos.csv", index=False)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for t in zones["Ticker"]:
    d = prices[t]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.vlines(d.index[-252:], d["Low"].iloc[-252:], d["High"].iloc[-252:], color="gray", lw=1)
    ax.plot(d["Close"].iloc[-252:], color="black", lw=1, label="Close")
    for name, start in anchors(t, d).items():
        ax.plot(avwap(d, start).reindex(d.index[-252:]), label=name)
    ax.set_title(t); ax.legend(fontsize=8); fig.autofmt_xdate()
    fig.savefig(f"site/{t}.png", dpi=110, bbox_inches="tight"); plt.close(fig)

def table(df):
    return '<div class="w">' + df.to_html(index=False, border=0) + "</div>" if len(df) else "<p>Signalų nėra.</p>"

charts = "".join(f'<details><summary>{t}</summary><img src="{t}.png" alt="{t}" loading="lazy"></details>' for t in zones["Ticker"])
page = f"""<!doctype html><html lang="lt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>AVWAP screeneris</title>
<style>:root{{color-scheme:light dark}}body{{font-family:system-ui;margin:16px}}.w{{overflow-x:auto}}
table{{border-collapse:collapse;font-size:14px}}td,th{{padding:6px 10px;border-bottom:1px solid #8886;white-space:nowrap;text-align:left}}
img{{max-width:100%}}summary{{padding:8px 0;font-weight:600}}</style></head><body>
<h1>AVWAP screeneris</h1><p>Žvakės data: {max_date.date()}</p>
<h2>Zonos</h2>{table(zones)}<h2>Grafikai</h2>{charts}
<h2>Visi palietimai</h2>{table(result)}
<p><a href="avwap_zonos.csv">Zonos CSV</a> · <a href="avwap_signalai.csv">Signalai CSV</a></p></body></html>"""
open("site/index.html", "w", encoding="utf-8").write(page)
