import pickle
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib as plt
import seaborn as sns
from PIL import Image
from tensorflow.keras.models import load_model
import tensorflow as tf
from streamlit_option_menu import option_menu

st.set_page_config(page_title='Lung Cancer Detection')

# Loading models
cancer_model = pickle.load(open('models/final_model.sav', 'rb'))

# Sidebar Menu
with st.sidebar:
    selection = option_menu('Lung Cancer Detection System',
    ['Introduction',
    'About the Dataset',
    'Lung Cancer Prediction'],
    icons=['activity','heart','person'],
    default_index=0)

# Introduction page
if selection == 'Introduction':
    gg = Image.open("images/lung-cancer.jpg")
    st.image(gg, caption='Introduction to Lung Cancer', width=600)

    st.title('How common is lung cancer?')
    st.write("Lung cancer (both small cell and non-small cell) is the second most common cancer in both men and women in the United States (not counting skin cancer). In men, prostate cancer is more common, while in women breast cancer is more common.")

    st.markdown("""
    The American Cancer Society’s estimates for lung cancer in the US for 2023 are:
    - About 238,340 new cases of lung cancer (117,550 in men and 120,790 in women)
    - About 127,070 deaths from lung cancer (67,160 in men and 59,910 in women)
    """)

    st.title("Is Smoking the only cause ?")
    mawen = Image.open("images/menwa.png")
    st.image(mawen, caption='Smoking is not the major cause', width=650)

    st.write("The association between air pollution and lung cancer has been well established for decades. The International Agency for Research on Cancer (IARC), the specialised cancer agency of the World Health Organization, classified outdoor air pollution as carcinogenic to humans in 2013, citing an increased risk of lung cancer from greater exposure to particulate matter and air pollution.")

    st.markdown("""
    - A 2012 study by Mumbai’s Tata Memorial Hospital found that 52.1 per cent of lung cancer patients had no history of smoking.
    - The study contrasted this with a Singapore study that put the number of non-smoking lung cancer patients at 32.5 per cent, and another in the US that found the number to be about 10 per cent.
    - The Tata Memorial study found that 88 per cent of female lung cancer patients were non-smokers, compared with 41.8 per cent of males.
    """)

    st.title("Not just a Delhi phenomenon ")
    stove = Image.open("images/stove.png")
    st.image(stove, caption='Smoking is not the major cause', width=650)

    st.markdown("""
    - In January 2017, researchers at AIIMS, Bhubaneswar, published a demographic profile of lung cancer in eastern India, which found that 48 per cent of patients had not been exposed to active or passive smoking.
    - 89 per cent of women patients had never smoked, while the figure for men was 28 per cent.
    - From available research, very little is understood about lung cancer among non-smokers in India. “We need more robust data to identify how strong is the risk and link,” Guleria of AIIMS says.
    """)

# About the Dataset page
if selection == 'About the Dataset':
    tab1, tab2, tab3, tab4 = st.tabs(["Dataset analysis", "Training Data", "Test Data", "Algorithms Used"])

    with tab1:
        st.header("Lung Cancer Dataset")
        data = pd.read_csv("datasets/data.csv")
        st.write(data.head(10))
        st.header("Pearson Correlation Matrix")
        coors = Image.open("images/coors.png")
        st.image(coors, caption='Pearson Correlation Matrix', width=800)

    with tab2:
        st.header("Lung Cancer Training Dataset")
        data = pd.read_csv("datasets/train.csv", index_col=0)
        st.subheader("X_Train Data")
        st.write(data)
        data = pd.read_csv("datasets/trainy.csv", index_col=0)
        st.subheader("Y_Train Data")
        st.dataframe(data, use_container_width=True)

    with tab3:
        st.header("Lung Cancer Test Dataset")
        data = pd.read_csv("datasets/testx.csv", index_col=0)
        st.subheader("X_Test Data")
        st.write(data)
        data = pd.read_csv("datasets/testy.csv", index_col=0)
        st.subheader("Y_Test Data")
        st.dataframe(data, use_container_width=True)

    with tab4:
        st.header("List of Algorithms Used")
        algo = Image.open("images/algo.png")
        st.image(algo, caption='ML Algorithms', width=500)

# Lung Cancer Prediction page
if selection == 'Lung Cancer Prediction':
    testx = pd.read_csv("datasets/testx.csv", index_col=0)
    testy = pd.read_csv("datasets/testy.csv", index_col=0)
    testx.reset_index(drop=True, inplace=True)
    testy.reset_index(drop=True, inplace=True)
    concate_data = pd.concat([testx, testy], axis=1)

    st.title('Lung Cancer Prediction using ML')
    idn = st.slider('Select any index from Testing Data', 0, len(concate_data)-1, 25)
    a = concate_data.iloc[idn]
    st.write("Displaying values of index ", idn)
    aa = list(concate_data.iloc[idn])
    if st.button('Show me this value'):
        st.write(aa)

    values = aa[:-1]  # exclude label column
    inputs = [st.text_input(col, value=str(val)) for col, val in zip(concate_data.columns[:-1], values)]

    if st.button('Lung cancer Test Result'):
        prediction = cancer_model.predict([inputs])
        if prediction[0] == 'High':
            st.error('The person is having lung cancer')
        elif prediction[0] == 'Medium':
            st.warning('The person has a chance of having lung cancer')
        else:
            st.success('The person does not have lung cancer')
            st.balloons()

    expander = st.expander("Here are some more random values from Test Set")
    expander.write(concate_data.head(5))

# Hide Streamlit's default menu/footer
hide_st_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
"""
st.markdown(hide_st_style, unsafe_allow_html=True)
