# R06 请求 JSON 并校验字段
import json

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
from llama_cpp import Llama

model_path = 'D:/Code/HuaWeiBei/model/qwen2-0_5b-instruct-q4_k_m.gguf'

def parse_reply(text, sample_id):
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or set(parsed) != {'sample_id', 'advice'}:
        return None
    advice = parsed['advice']
    if parsed['sample_id'] == sample_id and isinstance(advice, str) and advice.strip():
        return advice.strip()
    return None

profile = json.loads((data / 'R06_画像_模拟.json').read_text(encoding='utf-8'))
sample_id = profile['sample_id']
messages = [{'role': 'user', 'content': f"编号 {sample_id}，学习时间档位 {profile['studytime']}。输出 JSON 对象，含 sample_id 和中文建议 advice。"}]
llm = Llama(model_path=model_path, n_ctx=512, n_threads=4, n_gpu_layers=0, seed=41, verbose=False)
response = llm.create_chat_completion(messages=messages, response_format={'type': 'json_object'}, temperature=0.0, max_tokens=100)
raw_reply = response['choices'][0]['message']['content']
advice = parse_reply(raw_reply, sample_id)
result = {'messages': messages, 'raw': raw_reply, 'used_fallback': advice is None,
          'final': {'sample_id': sample_id, 'advice': advice or '制定一周复习安排，先做一组基础练习。'}}
(output / 'R06_report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(result)
