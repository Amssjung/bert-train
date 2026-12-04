import time

import pandas as pd
import requests
import streamlit as st

from config import Config

conf = Config()

st.set_page_config(page_title='中文文本风格识别', page_icon='📝', layout='wide')


@st.cache_data(ttl=10, show_spinner=False)
def fetch_health(api_url):
    response = requests.get(f'{api_url}/health', timeout=5)
    response.raise_for_status()
    return response.json()


def fetch_benchmark(api_url):
    response = requests.get(f'{api_url}/benchmark', timeout=5)
    return response.json() if response.status_code == 200 else None


def post(api_url, path, payload):
    response = requests.post(f'{api_url}{path}', json=payload, timeout=120)
    body = response.json()
    if response.status_code != 200:
        raise RuntimeError(body.get('error', f'HTTP {response.status_code}'))
    return body


def probability_frame(probs, display_names):
    frame = pd.DataFrame({
        '风格': [display_names.get(label, label) for label in probs],
        '概率': list(probs.values()),
    })
    return frame.sort_values('概率', ascending=False).set_index('风格')


st.title('中文文本风格识别')
st.caption('判断一段中文属于电商、新闻、科技还是口语风格。模型由 text-style 的 04-bert 训练，压缩版本来自 05-model-compression。')

with st.sidebar:
    st.header('服务')
    api_url = st.text_input('API 地址', conf.api_url).rstrip('/')
    try:
        health = fetch_health(api_url)
    except requests.RequestException:
        st.error('连不上预测服务。')
        st.code('cd text-style/06-app\npython api.py', language='bash')
        st.stop()
    st.success(f"已连接：{health['run']}")
    backends = health['backends']
    names = list(backends)
    default = names.index(health['default_backend']) if health['default_backend'] in names else 0
    backend = st.radio('模型', names, index=default, format_func=lambda name: name)
    st.caption(backends[backend])
    if st.button('刷新服务状态'):
        fetch_health.clear()
        st.rerun()

display_names = health['display_names']
single, batch, compare = st.tabs(['单条识别', '批量识别', '模型对比'])

with single:
    if 'text' not in st.session_state:
        st.session_state.text = ''
    st.write('试试示例：')
    columns = st.columns(len(health['examples']))
    for column, (label, example) in zip(columns, health['examples'].items()):
        if column.button(display_names.get(label, label), use_container_width=True, key=f'example-{label}'):
            st.session_state.text = example
    text = st.text_area('输入文本', key='text', height=160, placeholder='粘贴一段中文，比如商品详情、新闻稿、技术文档或聊天记录')
    st.caption(f'{len(text)} 字')
    if st.button('识别风格', type='primary', disabled=not text.strip()):
        start = time.time()
        try:
            with st.spinner('识别中...'):
                result = post(api_url, '/predict', {'text': text, 'backend': backend})
        except (RuntimeError, requests.RequestException) as exc:
            st.error(f'识别失败：{exc}')
        else:
            round_trip = (time.time() - start) * 1000
            left, right = st.columns([1, 2])
            with left:
                st.metric('风格', result['display'], help=result['label'])
                st.metric('置信度', f"{result['confidence']:.1%}")
                st.caption(f"模型耗时 {result['model_time_ms']:.1f} ms，请求往返 {round_trip:.1f} ms（{result['backend']}）")
            with right:
                st.bar_chart(probability_frame(result['probs'], display_names), horizontal=True)
            if result['confidence'] < 0.6:
                st.info('置信度较低：这段文本可能混合了多种风格，或者和训练数据差别较大。')

with batch:
    st.write('上传 CSV，需要有 `text` 列；如果还有 `label` 列，会顺便算准确率和 Macro-F1。')
    upload = st.file_uploader('CSV 文件', type=['csv'])
    if upload is not None:
        try:
            frame = pd.read_csv(upload, encoding='utf-8-sig')
        except Exception as exc:
            st.error(f'读取失败：{exc}')
            frame = None
        if frame is not None and 'text' not in frame.columns:
            st.error(f'找不到 text 列，现有的列：{list(frame.columns)}')
        elif frame is not None:
            frame['text'] = frame['text'].fillna('').astype(str)
            st.write(f'{len(frame)} 行')
            if st.button('开始批量识别', type='primary'):
                outputs = []
                progress = st.progress(0.0)
                try:
                    for start in range(0, len(frame), conf.max_batch):
                        chunk = frame['text'].iloc[start:start + conf.max_batch].tolist()
                        outputs.extend(post(api_url, '/predict_batch', {'texts': chunk, 'backend': backend})['results'])
                        progress.progress(min(1.0, (start + len(chunk)) / len(frame)))
                except (RuntimeError, requests.RequestException) as exc:
                    st.error(f'批量识别失败：{exc}')
                else:
                    frame['predicted'] = [item['label'] for item in outputs]
                    frame['风格'] = [item['display'] for item in outputs]
                    frame['confidence'] = [round(item['confidence'], 4) for item in outputs]
                    if 'label' in frame.columns:
                        from sklearn.metrics import f1_score
                        truth = frame['label'].astype(str)
                        accuracy = (truth == frame['predicted']).mean()
                        macro = f1_score(truth, frame['predicted'], average='macro')
                        a, b = st.columns(2)
                        a.metric('准确率', f'{accuracy:.2%}')
                        b.metric('Macro-F1', f'{macro:.4f}')
                    st.bar_chart(frame['风格'].value_counts())
                    st.dataframe(frame, use_container_width=True, hide_index=True)
                    st.download_button(
                        '下载结果 CSV',
                        frame.to_csv(index=False).encode('utf-8-sig'),
                        file_name='style_predictions.csv',
                        mime='text/csv',
                    )

with compare:
    report = fetch_benchmark(api_url)
    if report is None:
        st.info('还没有压缩对比结果。在 05-model-compression 里运行 `python benchmark.py` 后刷新。')
    else:
        rows = report['rows']
        table = pd.DataFrame({
            '模型': [row['model'] for row in rows],
            '测试集 Macro-F1': [f"{row['test_macro_f1']:.4f}" for row in rows],
            'F1 下降': [f"{row['f1_drop']:.4f}" for row in rows],
            '大小 (MB)': [f"{row['size_mb']:.1f}" for row in rows],
            'CPU 单条延迟 (ms)': [f"{row['cpu_latency_ms']:.1f}" for row in rows],
            '加速比': [f"{row['speedup']:.2f}x" for row in rows],
        })
        st.caption(f"老师模型 {report['run']}，CPU 上逐条请求（batch=1）的延迟中位数")
        st.dataframe(table, use_container_width=True, hide_index=True)
        tolerance = report['tolerance']
        good = [row for row in rows[1:] if row['f1_drop'] <= tolerance and row['speedup'] > 1.2]
        if good:
            pick = min(good, key=lambda row: row['cpu_latency_ms'])
            st.success(
                f"推荐 CPU 部署用 {pick['model']}：Macro-F1 只下降 {pick['f1_drop']:.4f}（容忍 {tolerance}），"
                f"速度是完整模型的 {pick['speedup']:.1f} 倍，体积 {pick['size_mb']:.0f} MB。"
            )
        else:
            st.warning(f'没有压缩模型能同时做到 F1 下降不超过 {tolerance} 且提速 1.2 倍以上，建议继续用完整模型。')
