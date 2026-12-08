# Q06 检查两行回复，失败时回退
import json

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
from llama_cpp import Llama

model_path = 'D:/Code/HuaWeiBei/model/qwen2-0_5b-instruct-q4_k_m.gguf'
profile = json.loads((data / 'Q06_画像_模拟.json').read_text(encoding='utf-8'))
sample_id = profile['sample_id']

def valid(reply):
    lines = reply.strip().splitlines()
    return (len(lines) == 2 and lines[0] == f'样本：{sample_id}' and lines[1].startswith('建议：')
            and bool(lines[1][3:].strip()))

messages = [{'role': 'user', 'content': f"编号 {sample_id}，挂科 {profile['failures']} 次。仅输出两行：样本：编号，再换行写建议：一句建议。"}]
llm = Llama(model_path=model_path, n_ctx=512, n_threads=4, n_gpu_layers=0, seed=41, verbose=False)
response = llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=84)
raw_reply = response['choices'][0]['message']['content']
accepted = valid(raw_reply)
fallback = '先复习上一单元错题，再整理两道仍做错的题。'
advice = raw_reply.strip().splitlines()[1][3:].strip() if accepted else fallback
tests = {'valid': f'样本：{sample_id}\n建议：复习错题', 'wrong_id': '样本：OTHER\n建议：复习错题',
         'blank_advice': f'样本：{sample_id}\n建议： ', 'extra_line': f'样本：{sample_id}\n建议：复习错题\n补充说明'}
result = {'messages': messages, 'raw': raw_reply, 'used_fallback': not accepted,
          'advice': advice, 'checks': {key: valid(text) for key, text in tests.items()}}
(output / 'Q06_report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(result)
