import streamlit as st
import requests
import time

st.title('Class Prediction')
text_input = st.text_area(
    'please input text',
    '两天价网站背后重重迷雾：做个网站究竟要多少钱'
)
if st.button('Predict'):
    data = {'text': text_input}
    url = 'http://127.0.0.1:8030/predict'
    start_time = time.time()
    try:
        response = requests.post(
            url,
            json=data
        )
        total_time = (time.time() - start_time) * 1000
        if response.status_code == 200:
            result = response.json()
            label = result['pred_class']
            st.success(f'The predicted class is: {label}')
            st.info(f'Request time: {total_time:.2f} ms')
        else:
            st.error(f'Error: {response.status_code}')
    except Exception as e:
        st.error(f'Error: {str(e)}')
st.write('please confirm your web is running at localhost:8030')
