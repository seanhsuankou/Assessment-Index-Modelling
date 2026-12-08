import datetime as dt
import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

class IndexModel:
    def __init__(self) -> None:
        df_px = pd.read_csv("data_sources/stock_prices.csv")  # load from folder "data_sources"
        df_px["Date"] = pd.to_datetime(df_px["Date"], dayfirst = True)  # adjust date format
        self.df_px = df_px.set_index("Date").sort_index().astype(float)  # set index, convert to float
        self.s_final = pd.Series(dtype = float, name = "index_level") # final output dataframe

    def calc_index_level(self, start_date: dt.date, end_date: dt.date) -> None:
        df_px = self.df_px

        # 1. Monthly Selection
        df_px_bme = df_px.asfreq("BME")  # pick business month-end
        df_ranks = df_px_bme.rank(axis=1, ascending=False, method="first")  # rank value, 1 being the largest

        df_weights_m = pd.DataFrame(
            np.select([df_ranks == 1, df_ranks == 2, df_ranks == 3], [0.5, 0.25, 0.25], default=0.0),
            index=df_ranks.index,
            columns=df_ranks.columns,
        )  # assign weightings by month-end
        df_weights_m.index += BDay(1)  # effective on month-start

        # 2. Rebalance
        # 2.(1) Monthly level growth (first BDay still takes the previous month's basket)
        df_weights = df_weights_m.reindex(df_px.index).ffill().shift()  # month-start weightings re-indexed to daily
        df_px_base = df_px.asfreq("BMS").reindex(df_px.index).ffill().shift()  # month-start price re-indexed to daily
        s_growth = (df_weights * df_px / df_px_base).sum(axis=1, min_count=1)  # MTD

        # 2.(2) Chain months together
        s_rebal = s_growth.asfreq("BMS").fillna(1).cumprod()  # since-start growth on every BMS
        s_base = s_rebal.reindex(df_px.index).ffill().shift()  # since-start growth of every month expanded to daily

        s_final = (s_base * s_growth).fillna(1)  # BMS value * MTD

        # 3. Backtest
        s_final = s_final.loc[pd.Timestamp(start_date):pd.Timestamp(end_date)]
        s_final = s_final / s_final.iloc[0] * 100
        self.s_final = s_final.rename("index_level").rename_axis("Date")

    def export_values(self, file_name: str) -> None:
        df_out = self.s_final.reset_index()
        df_out["Date"] = df_out["Date"].dt.strftime("%d/%m/%Y")
        df_out.to_csv(file_name, index = False)
