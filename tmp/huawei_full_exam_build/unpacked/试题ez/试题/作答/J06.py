# J06 加载 Qwen2 并提取助手文本
import json

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
from llama_cpp import Llama

model_path = 'D:/Code/HuaWeiBei/model/qwen2-0_5b-instruct-q4_k_m.gguf'
profile = json.loads((data / 'J06_画像_模拟.json').read_text(encoding='utf-8'))
prompt = f"学习时间档位 {profile['studytime']}，曾挂科 {profile['failures']} 次。请给一句中文复习建议。"
messages = [{'role': 'user', 'content': prompt}]
llm = Llama(model_path=model_path, n_ctx=512, n_threads=4, n_gpu_layers=0, seed=41, verbose=False)
response = llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=84)
reply = response['choices'][0]['message']['content']
result = {'messages': messages, 'reply': reply, 'finish_reason': response['choices'][0]['finish_reason']}
(output / 'J06_chat.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(reply)
