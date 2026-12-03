import time
import requests
import streamlit as st

st.title('Class Prediction')
text_input = st.text_area('Please input text', '中华女子学院：本科层次仅1专业招男生')
if st.button('predict'):
    data = {'text': text_input}
    url = 'http://127.0.0.1:8090/predict'
    start_time = time.time()
    try:
        response = requests.post(url, json=data)
        elapsed_time = (time.time() - start_time) * 1000
        if response.status_code == 200:
            result = response.json()
            st.success(f"result:{result['pred_class']}")
            st.info(f"request time:{elapsed_time:.2f}ms")
        else:
            st.error(f"error:{response.status_code}, {response.json()['error']}")
    except Exception as e:
        st.error(f"error:{str(e)}")
st.write('Please ensure your server is running and the port is correct')
