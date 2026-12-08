# V06 复用本地模型，逐人独立生成
import json

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
from llama_cpp import Llama

model_path = 'D:/Code/HuaWeiBei/model/qwen2-0_5b-instruct-q4_k_m.gguf'
profiles = json.loads((data / 'V06_批量画像_模拟.json').read_text(encoding='utf-8'))
llm = Llama(model_path=model_path, n_ctx=512, n_threads=4, n_gpu_layers=0, seed=41, verbose=False)
records = []
for profile in profiles:
    sample_id = profile['sample_id']
    prompt = f"样本 {sample_id} 学习时间档位 {profile['studytime']}，曾挂科 {profile['failures']} 次。给一句中文学习建议。"
    messages = [{'role': 'user', 'content': prompt}]
    response = llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=84)
    reply = response['choices'][0]['message']['content']
    records.append({'sample_id': sample_id, 'messages': messages, 'reply': reply})
(output / 'V06_batch.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
print(records)
