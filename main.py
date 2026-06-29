from embedder import Embedder
from tqdm.auto import tqdm
import numpy as np
import os
model = Embedder()
v_query =model.encode("How does approximate nearest neighbor search work?")


xxx=np.array  (v_query)

xxx[0]
from gitsource import GithubRepositoryDataReader

reader = GithubRepositoryDataReader(
    repo_owner="DataTalksClub",
    repo_name="llm-zoomcamp",
    commit_id="8c1834d",
    allowed_extensions={"md"},
    filename_filter=lambda path: "/lessons/" in path,
)


documents = [file.parse() for file in reader.read()]

len(documents)
texts = []

for doc in documents:
    filename =doc["filename"]
   
    if filename=="02-vector-search/lessons/07-sqlitesearch-vector.md" :
                   text = doc["filename"] + " " + doc["content"]
                   texts.append(text)


print (texts [0])
batch_size = 50
vectors = []


for i in tqdm(range(0, len(texts), batch_size)):
    batch = texts[i:i + batch_size]
    
    batch_vectors = model.encode_batch(batch)
    vectors.extend(batch_vectors)

len(vectors)

import numpy as np
X = np.array(vectors)
scores = X.dot(v_query)


print(scores)

texts=[]
for doc in documents:
   
                   text = doc["filename"] + " " + doc["content"]
                   texts.append(text)
from gitsource import chunk_documents

chunks = chunk_documents(documents, size=2000, step=1000)
vectors = []
len(texts)
len(chunks)
texts = [doc["filename"] + " " + doc["content"] for doc in chunks]
X= []
eaz=len(chunks)
from tqdm.auto import tqdm
import numpy as np

batch_size = 50
vectors = []

for i in tqdm(range(0, len(texts), batch_size)):
    batch = texts[i:i + batch_size]
    batch_vectors = model.encode_batch(batch)
    batch_vectors.shape
    vectors.extend(batch_vectors)

X = np.array(vectors)

len(vectors)
scores = []

for i in range(len(vectors)):
    score = v_query.dot(vectors[i])
    scores.append(score)




idx = np.argmax(scores)
idx, scores[idx]
top5 = np.argsort(scores)[-5:]
print ("Which file does the highest-scoring chunk belong to (its filename)?")
Hscore= chunks[idx]['filename']
print (Hscore)


print("Which file is the filename of the first result?")
from minsearch import VectorSearch
query ="What metric do we use to evaluate a search engine?"
query2="How do I store vectors in PostgreSQL?"
v_query2=model.encode(query2)
v_query= model.encode(query)
vindex = VectorSearch()
vindex.fit(X, chunks)
vectors_results =vindex.search(v_query)

filename=vectors_results[0]['filename']
print (query)
print (filename)
from minsearch import Index

index = Index(
    text_fields=["content"],
    keyword_fields=["filename"]
)
index.fit(chunks)

print ("Take the top 5 results from each method. Which file shows up in the vector results but not in the text results?")

vectors_results =vindex.search(v_query2)
vectors = [doc["filename"] for doc in vectors_results]
results2 =index.search(query2)
texts = [doc["filename"] for doc in results2]


for i,value in enumerate(vectors):
        if value not in texts :
                print (value)



def rrf(result_lists, k=60, num_results=5):
    scores = {}
    docs = {}

    for results in result_lists:
        for rank, doc in enumerate(results):
            key = (doc["filename"], doc["start"])
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
            docs[key] = doc

    ranked = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in ranked[:num_results]]


query3="How do I give the model access to tools?"
vquery3=model.encode(query3)
vectors_res= vindex.search(vquery3,  num_results=5)
txt_results=index.search(query3, num_results=5)

results = rrf([vectors_res, txt_results])
filenam=results[0]['filename']

print("How do I give the model access to tools? with rrf")
print (filenam)