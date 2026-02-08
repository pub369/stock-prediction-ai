from data_fetcher import fetch_stock_data
import streamlit as st
import pandas as pd
from data_fetcher import StockDataFetcher
from technical_indicators import calculate_rsi, calculate_macd


st.set_page_config(page_title="Stock Prediction AI", layout="centered")

st.title("📈 Stock Prediction AI")
st.write("Datos reales desde Yahoo Finance")

# INPUT
ticker = st.text_input("Ticker de la acción (ej: AAPL, MSFT, TSLA)", value="AAPL")

# BOTÓN
if st.button("Obtener datos"):
    try:
        with st.spinner("Descargando datos desde Yahoo Finance..."):
            df = fetch_stock_data(ticker)

        if df is not None and not df.empty:
            st.success(f"Datos obtenidos para {ticker}")

            # Mostrar últimos precios
            st.subheader("📊 Últimos datos")
            st.dataframe(df.tail())

            # Gráfico de precio
            st.subheader("📈 Precio de cierre")
            st.line_chart(df["Close"])

            # MACD
            if "MACD" in df.columns:
                st.subheader("📊 MACD")
                st.line_chart(
                    pd.DataFrame({
                        "MACD": df["MACD"],
                        "Señal": df["MACD_signal"]
                    })
                )

            # RSI
            if "RSI" in df.columns:
                st.subheader("📊 RSI")
                st.line_chart(df["RSI"])

        else:
            st.error("No se pudieron obtener datos. Revisa el ticker.")

    except Exception as e:
        st.error(f"Error: {e}")