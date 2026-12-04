import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 让本目录的脚本能 import 上一级的 common 包


class Config:
    def __init__(self):
        self.host = '127.0.0.1'
        self.port = 8090
        self.api_url = f'http://{self.host}:{self.port}'
        self.web_dir = Path(__file__).resolve().parent / 'web' / 'dist'  # 打包好的前端页面
        self.default_backend = 'bert'
        self.max_batch = 256
        self.max_chars = 5000
        self.display_names = {
            'ecomm': '电商',
            'news': '新闻',
            'tech': '科技',
            'spoken': '口语',
        }
        self.examples = {
            'ecomm': '2024夏季新款冰丝阔腿裤女高腰垂感宽松显瘦直筒休闲拖地长裤',
            'news': '新华社北京3月5日电 国家统计局今天发布数据，一季度国内生产总值同比增长5.3%，经济运行开局良好。',
            'tech': '在 Kubernetes 集群中部署推理服务时，建议为每个 Pod 设置 GPU 资源上限，并通过 HPA 按 QPS 自动扩缩容。',
            'spoken': '哎你说咱周末去哪儿玩啊？我是真不想在家待着了，要不一块儿去吃火锅呗',
        }
