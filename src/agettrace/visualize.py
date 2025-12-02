"""Plotting helpers using Matplotlib and Plotly."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px


def class_balance_pie(df: pd.DataFrame, label_col: str = "age_group"):
    counts = df[label_col].value_counts()
    fig = px.pie(values=counts.values, names=counts.index, title="Class Balance")
    return fig


def average_wordcount_bar(df: pd.DataFrame, label_col: str = "age_group"):
    grouped = df.groupby(label_col)["word_count"].mean().sort_values()
    fig, ax = plt.subplots()
    grouped.plot(kind="bar", ax=ax, color="#3b8beb")
    ax.set_ylabel("Average Words per Post")
    ax.set_title("Writing Length by Age Group")
    return fig
