from langchain_community.document_loaders import TextLoader
from bs4 import BeautifulSoup
import os

base = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(base, 'test.html')

loader = TextLoader(input_path, encoding='utf-8')
documents = loader.load()


def remove_html_tags(text):
	soup = BeautifulSoup(text, "html.parser")
	# print(soup)
	return soup.get_text()


plain_text = remove_html_tags(documents[0].page_content)
print(plain_text)
