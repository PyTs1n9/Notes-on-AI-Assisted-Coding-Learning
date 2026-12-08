# S06 把风险画像传进聊天消息
import json

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
from llama_cpp import Llama

model_path = 'D:/Code/HuaWeiBei/model/qwen2-0_5b-instruct-q4_k_m.gguf'
profile = json.loads((data / 'S06_画像_模拟.json').read_text(encoding='utf-8'))
payload = json.dumps(profile, ensure_ascii=False)
messages = [
    {'role': 'system', 'content': '仅根据所给画像，用中文给一条简短可执行的学习建议。'},
    {'role': 'user', 'content': '学业画像如下：\n' + payload},
]
llm = Llama(model_path=model_path, n_ctx=512, n_threads=4, n_gpu_layers=0, seed=41, verbose=False)
response = llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=84)
result = {'messages': messages, 'reply': response['choices'][0]['message']['content'],
          'finish_reason': response['choices'][0]['finish_reason']}
(output / 'S06_chat.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(result['reply'])
