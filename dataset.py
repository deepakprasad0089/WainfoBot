from langchain_community.vectorstores import Pinecone
from pinecone import Pinecone as pc
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, HumanMessage
import re
import os
import json
from dotenv import load_dotenv


HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")



#OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
PINECONE_API_KEY  = os.getenv('PINECONE_API_KEY')
PINECONE_API_ENV = os.getenv('PINECONE_API_ENV')

HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

#embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class JSONDatabase:
  """
  A class representing a simple local JSON database.
  """

  def __init__(self, filename):
    """
    Creates a new JSON database using the specified filename.

    :param filename: The name of the JSON file to use for the database.
    """

    # Define the database file and load its contents
    self.filename = filename
    self.db = self._load_db()

  def _load_db(self):
    """
    Loads the JSON database from the file.
    If the file does not exist or is not valid JSON, returns an empty dictionary.

    :return: A dictionary representing the JSON database.
    """

    try:
      with open(self.filename, 'r') as f:
        return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
      return {}

  def _write_db(self):
    """
    Writes the JSON database to the file.
    """

    with open(self.filename, 'w') as f:
      json.dump(self.db, f)

  def add_item(self, key, value):
    # Check if the database already contains an item with the specified key
    if key in self.db:
      # If it does, append the new value to the list of values for that key
      self.db[key] = value
      self._write_db()
    else:
      self.db[key] = value
      self._write_db()

  def read_item(self, key):
    """Reads an item from the database with the specified key."""
    return self.db.get(key, None)

  def change_item(self, key, value):
    """Changes the value of an item in the database with the specified key."""
    if key in self.db:
      self.db[key] = value
      self._write_db()

  def remove_item(self, key):
    """Removes an item from the database with the specified key."""
    if key in self.db:
      del self.db[key]
      self._write_db()


def checkTexts():
  db = JSONDatabase('database.json')
  textName = "datasets/" + db.read_item('selected_dataset') + '.txt'
  print(textName)
  if not os.path.exists(textName):
    return False

  print("FOUND")
  with open(textName, 'r') as f:
    texts = f.read().splitlines()

  return texts, textName


def askText(questionasked):

  texts, doc_name = checkTexts()
  if texts == False:
    return False
  pcone = pc(
    api_key=PINECONE_API_KEY
  )

  
  print("visible indexes:", pcone.list_indexes())
  index_name = "test-2"  # put in the name of your pinecone index here
  docsearch = Pinecone.from_texts(texts, embeddings, index_name=index_name, namespace=doc_name)
  print("DocSeach Done")
 

    # Use Hugging Face LLM
  llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1-0528", task="text-generation",
    max_new_tokens=512,
    do_sample=False,
    repetition_penalty=1.03,
    temperature=0.0,
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN
)

  chat_model = ChatHuggingFace(llm=llm)
  docs = docsearch.similarity_search(questionasked)
  doc_texts = []
  for i, d in enumerate(docs, start=1):
      content = getattr(d, "page_content", None) or str(d)
      doc_texts.append(f"--- DOCUMENT {i} ---\n{content}")

  context = "\n\n".join(doc_texts)


  
  system_text = f"""
  You are an assistant. Use ONLY the provided DOCUMENTS below to answer the user's question.
  Do NOT output any internal chain-of-thought, deliberation, analysis, hidden reasoning, or annotations.
  Do NOT include any <think>...</think> blocks or "Thought:" / "Thinking:" sections.
  Return only the final answer the user should see, nothing else.
  Other than the text not related to doc reply normally
  
  DOCUMENTS:
  {context}
  """

  messages = [
      SystemMessage(content=system_text.strip()),
      HumanMessage(content=questionasked)
  ]

  resp = chat_model.invoke(messages)
  print(resp.content)
  
  # Robust extraction of response text (supports different wrapper shapes)
  raw = (
      getattr(resp, "content", None)
      or getattr(resp, "text", None)
      or (resp.get("generated_text") if isinstance(resp, dict) and "generated_text" in resp else None)
      or (resp.get("output") if isinstance(resp, dict) and "output" in resp else None)
      or str(resp)
  )

  # Sanitization: remove common thought markers and extra whitespace
  # 1) remove any <think>...</think> blocks (dot matches newline, case-insensitive)
  clean = re.sub(r"(?is)<think.*?>.*?</think>", "", raw)

  # 2) remove lines that start with 'Thought:' / 'Thinking:' (case-insensitive)
  clean = re.sub(r"(?im)^(thoughts?:|thinking:).*$", "", clean, flags=re.MULTILINE)

  # 3) collapse multiple blank lines and trim
  clean_text = re.sub(r"\n\s*\n+", "\n\n", clean).strip()

  print("Final  Answer")
  print(clean_text)
  return clean_text
