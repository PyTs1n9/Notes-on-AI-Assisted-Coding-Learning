from langchain_community.document_loaders import TextLoader
import os, json

base = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(base, 'test.html')
output_path = os.path.join(base, 'documents.json')

loader = TextLoader(input_path, encoding='utf-8')
documents = loader.load()

document_data = []

for doc in documents:
	item = {
		"page_content": doc.page_content,
		"metadata": doc.metadata
	}
	document_data.append(item)

json_path = os.path.join(os.path.dirname(input_path), "documents.json")

with open(json_path, "w", encoding="utf-8") as f:
	json.dump(document_data, f, ensure_ascii=False, indent=2)
