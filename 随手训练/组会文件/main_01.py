from langchain_community.document_loaders import TextLoader
import os

base = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(base, 'test.html')

loader = TextLoader(input_path, encoding='utf-8')
documents = loader.load()

print(documents)