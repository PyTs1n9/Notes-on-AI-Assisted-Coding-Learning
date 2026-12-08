from dataclasses import dataclass
from textwrap import dedent

RAW = "raw = pd.read_csv('D:/Code/HuaWeiBei/dataset/student-mat.csv', sep=';')"
FEATURES = """X = raw[['studytime', 'failures', 'traveltime', 'age']]
y = (raw['G3'] < 10).astype(int)"""
PATHS = """from pathlib import Path

here = Path(__file__).resolve().parent
data = here.parent / 'data'
output = here / 'outputs'
output.mkdir(exist_ok=True)"""
LLM = """from llama_cpp import Llama

model_path = 'D:/Code/HuaWeiBei/model/qwen2-0_5b-instruct-q4_k_m.gguf'"""
WEIGHT = "Llama(model_path=model_path, n_ctx=512, n_threads=4, n_gpu_layers=0, seed=41, verbose=False)"
REPLY = "response['choices'][0]['message']['content']"
CHAT = "llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=84)"


@dataclass(frozen=True)
class Task:
    title: str
    source: str
    prompt: str
    outputs: str
    variation: str
    code: str
    holes: tuple


def fmt(code):
    # Replace file-local macros when authoring the blank scripts, not when students run them.
    out = dedent(code).strip() + '\n'
    for key, value in [('RAW', RAW), ('FEATURES', FEATURES), ('PATHS', PATHS), ('LLM', LLM), ('WEIGHT', WEIGHT), ('REPLY', REPLY), ('CHAT', CHAT)]:
        out = out.replace(f'@@{key}@@', value)
    return out


def ml_setup(seed, size=0.25):
    return f'''import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

@@RAW@@
@@FEATURES@@
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size={size}, random_state={seed}, stratify=y
)
'''


# Input tables use semicolons. Empty cells remain on records through CSV reading.
def csv(text):
    return dedent(text).strip() + '\n'
