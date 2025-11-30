# %%
import dspy

# %%
from dspy import InputField,OutputField,Predict,ChainOfThought,ReAct

# %% [markdown]
# ##### LLM Setup

# %%
import os
from dotenv import load_dotenv

# %%
load_dotenv()
def load_llm_gemini():
    """
    Configure DSPy to use the Google Gemini API.
    """
    # 1. Get the API Key from environment variables
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    
    if not gemini_api_key:
        print("Warning: GEMINI_API_KEY environment variable not set.")
        # Raise an error or exit if the key is mandatory
        # return None 

    # 2. Configure DSPy to use the Gemini model
    # gemini-2.5-flash is fast and great for a free tier/general tasks
    llm = dspy.LM(
        model="gemini/gemini-2.5-flash", 
        api_key=gemini_api_key
    )
    
    dspy.configure(lm=llm)
    print("DSPy configured with Gemini 2.5 Flash!")
    return llm

load_llm_gemini()


# %%
# def load_llm():
#     """
#     Configure DSPy to use your local Ollama model.
#     Must be called before using any DSPy modules.
#     """
#     llm = dspy.LM("ollama/phi3.5")
#     dspy.configure(lm=llm)
#     return llm
# load_llm()

# %% [markdown]
# ## Signatures & Modules

# %% [markdown]
# #### NL to SQL

# %%
class NLSQLSignature(dspy.Signature):
    """Convert natural language questions to SQL query based on a schema."""
    question = dspy.InputField(desc="user question")
    db_schema = dspy.InputField(desc="Database schema")
    sql = dspy.OutputField(desc="SQL Only")


class NLSQLModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predictor=dspy.Predict(NLSQLSignature)
    
    def forward(self,question,schema):
        result=self.predictor(question=question,db_schema=schema)
        sql_result= result.get("sql","NO Query generated") or ""
        return {"sql": sql_result}

# %%
# nl_test= NLSQLModule()
# schema="Table employees with columns id, name, age, department"
# question="Get the names of employees older than 30 and working in the department lol."
# result= nl_test(question=question,schema=schema)

# %%
# print("Generated SQL:", result)

# %% [markdown]
# #### Router

# %%
class Routersignature(dspy.Signature):
    """ Routing the graph between Rag, SQL and Hybird """
    question: str = InputField(desc="the user question")
    mode: str = OutputField(desc="to answer this question, should we use rag using documents of the company, sql query from our database, or hybrid, answer with one choice/word from tese ['rag','sql','hybrid']")

class RouterModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = Predict(Routersignature)

    def forward(self, question: str):
        result = self.predict(question=question)
        mode = str(result.mode).strip().lower()
    
        return {"mode": mode}

# %%
# test_router=RouterModule()

# %%
# result=test_router(question="how many customers do they ordered after June 2024")
# print(result)

# %% [markdown]
# #### RAG Retrieval

# %%
import os
import re
from rank_bm25 import BM25Okapi
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
nltk.download('stopwords')
nltk.download('punkt_tab')
stop_words = set(stopwords.words('english'))

# %%
class BM25Retriever:
    """
      1. loading docs
      2. Splitting into chunks
      3. tokenizing and indexing using BM25
      4. returning top-k chunks
    """

    def __init__(self, docs_folder="docs"):
        self.docs_folder = docs_folder #path
        self.chunks = [] #chunks
        self.tokenized_chunks = [] #after tokenizing
        self.bm25 = None #bm25 model

        self.load_and_chunk()
        self.build_bm25()

    # preprocessing
    def preprocess(self, text):
        text = text.lower()
        tokens = nltk.word_tokenize(text)
        tokens = [token for token in tokens if token.isalpha()]
        tokens = [token for token in tokens if token not in stop_words]
        tokens = [stemmer.stem(token) for token in tokens]
        
        return tokens

    
    # loading and splitting
    def load_and_chunk(self):
        chunk_id = 0

        for filename in os.listdir(self.docs_folder):
            if not filename.endswith(".md"):
                continue

            path = os.path.join(self.docs_folder, filename)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

            # split as paragraphs 
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

            # print(f"Loaded {len(paragraphs)} paragraphs from {filename}")

            for i, part in enumerate(paragraphs):
                self.chunks.append({
                    "id": f"chunk{chunk_id}",
                    "filename": filename.replace(".md", ""),
                    "text": part
                })
                chunk_id += 1
            
            # print("first chunk:", self.chunks[-1])

    # Tokeninzing & BM25 indexing
    def build_bm25(self):
        self.tokenized_chunks = [self.preprocess(chunk["text"]) for chunk in self.chunks]
        if self.tokenized_chunks:
            self.bm25 = BM25Okapi(self.tokenized_chunks)

    # retr chunks
    def retrieve(self, query: str, k: int = 5):
        """
            id, content, source (filename), score.
        """
        query_tokens = self.preprocess(query) 
        # print("Query tokens:", query_tokens)
        scores = self.bm25.get_scores(query_tokens)
        # print("Scores:", scores)

        score_index_pairs = []
        for i in range(len(scores)):
            score_index_pairs.append([scores[i], i])

        score_index_pairs.sort(reverse=True)
        top_related_indices = [pair[1] for pair in score_index_pairs[:k]]
        print("Top related indices:", top_related_indices)

        results = []
        for idx in top_related_indices:
            if scores[idx] <= 0:
                continue
            chunk = self.chunks[idx]
            results.append({
                "id": chunk["id"],
                "filename": chunk["filename"],
                "score": float(scores[idx]),
                "text": chunk["text"]
            })

        return results

# %%
# mytest = BM25Retriever()
# print(mytest.retrieve("According to the product policy, what is the return window (days) for unopened Beverages?"))

# %% [markdown]
# #### SQLite and execution

# %%
import sqlite3

class SQLiteTool:
    def __init__(self, db_path="data/northwind.sqlite"):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row

    def run_sql(self, sql):
        try:
            cur = self.conn.cursor()
            cur.execute(sql)

            if cur.description:
                rows = [dict(row) for row in cur.fetchall()]
            else:
                rows = []

            return {
                "success": True,
                "rows": rows,
                "error": "",
                "sql": sql
            }

        except Exception as e:
            return {
                "success": False,
                "rows": [],
                "error": str(e),
                "sql": sql
            }

    def get_tables(self):
        cur = self.conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
        return [row[0] for row in cur.fetchall()]

    def get_schema(self, table=None):
        schema = {}
        for table in self.get_tables():
            cur = self.conn.cursor()
            cur.execute(f"PRAGMA table_info('{table}')")
            cols = []
            for row in cur.fetchall():
                cols.append({
                    "name": row[1]
                    ,"type": row[2]
                })
            schema[table] = cols
        return schema

# %%
# mytest=SQLiteTool()
# print((mytest.get_schema()))
# res= mytest.run_sql("SELECT * FROM Orders LIMIT 1;")
# print(res)
# # print("Success:", success) 
# # print("Rows:", rows)
# # print("Error:", error)

# %% [markdown]
# #### Planner

# %%
class PlannerSignature(dspy.Signature):
    """ -date ranges
        - category
        - KPI
    """
    question = InputField(desc="the user question")

    start_date = OutputField(desc="start date extracted from question, YYYY-MM-DD")
    end_date = OutputField(desc="end date extracted from question, YYYY-MM-DD")
    category = OutputField(desc="product category or item, e.g., Beverages, Produce, Dairy")
    kpi = OutputField(desc="sales, revenue, orders, margin, etc.")
    filters = OutputField(desc="any additional filters like customer name, region, employee")


class PlannerModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = Predict(PlannerSignature)

    def forward(self, question: str):
        result = self.predict(question=question)
        return {
            "start_date": result.start_date,
            "end_date": result.end_date,
            "category": result.category,
            "kpi": result.kpi,
            "filters": result.filters
        }

# %%
# test_planner=PlannerModule()
# question="how many cutomers that ordered Meat between june and augest 2025?"
# res=test_planner(question=question)
# print(res)


