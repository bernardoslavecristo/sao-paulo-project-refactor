import streamlit as st
import pandas as pd, joblib, json, os
import plotly.express as px

st.set_page_config(page_title="Preços de Aluguéis - SP", layout="wide")
st.title("Previsão de Preço Justo de Aluguéis — São Paulo")

df = pd.read_csv('sao-paulo-properties-april-2019.csv')

districts = df['District'].dropna().unique().tolist()
district_choice = st.sidebar.selectbox("Filtrar por bairro", ["Todos"] + sorted(districts))
if district_choice != "Todos":
    df = df[df['District'] == district_choice]

st.subheader("Dados")
st.dataframe(df.head())

if 'Latitude' in df.columns and 'Longitude' in df.columns:
    fig = px.scatter_mapbox(df, lat="Latitude", lon="Longitude", hover_name="District", zoom=10)
    fig.update_layout(mapbox_style="open-street-map")
    st.plotly_chart(fig)

if os.path.exists('model.pkl'):
    model = joblib.load('model.pkl')
    with open('model_meta.json') as f:
        meta = json.load(f)
    st.sidebar.success(f"Modelo: MAE={meta['mae']}, R2={meta['r2']}")
else:
    st.sidebar.error("Modelo não encontrado.")

st.sidebar.header("Prever preço")
inputs = {f: st.sidebar.number_input(f, value=1 if f != 'Size' else 45) for f in ['Condo','Size','Rooms','Toilets','Suites','Parking']}
for f in ['Elevator','Furnished','Swimming Pool','New']:
    inputs[f] = st.sidebar.selectbox(f, [0,1], index=0)

if st.sidebar.button("Calcular Preço"):
    X_pred = pd.DataFrame([inputs])
    pred = model.predict(X_pred)[0]
    st.sidebar.success(f"Preço estimado: R${pred:.2f}")