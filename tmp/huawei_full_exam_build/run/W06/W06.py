# W06 把可信数值写入离线报告
import json

from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)
from llama_cpp import Llama

model_path = 'D:/Code/HuaWeiBei/model/qwen2-0_5b-instruct-q4_k_m.gguf'
profile = json.loads((data / 'W06_预警画像_模拟.json').read_text(encoding='utf-8'))
alert = profile['probability'] >= profile['threshold']
details = dict(profile, alert=alert)
messages = [{'role': 'user', 'content': '根据以下匿名画像写一句中文学习建议，只输出建议。\n' + json.dumps(details, ensure_ascii=False)}]
llm = Llama(model_path=model_path, n_ctx=512, n_threads=4, n_gpu_layers=0, seed=41, verbose=False)
response = llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=84)
reply = response['choices'][0]['message']['content']
advice = reply.strip() or '本周复习两类易错题并记录订正过程。'
final = {'sample_id': profile['sample_id'], 'probability': profile['probability'],
         'threshold': profile['threshold'], 'alert': alert, 'advice': advice}
result = {'messages': messages, 'raw_reply': reply, 'final': final}
(output / 'W06_report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(result)
