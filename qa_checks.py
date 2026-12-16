"""Basic offline QA for model artifacts and aggregated data; no Streamlit dependency."""
from pathlib import Path
import numpy as np,pandas as pd,joblib,json
P=Path(__file__).parent
r=pd.read_csv(P/'customer_segments.csv');s=pd.read_csv(P/'segment_summary.csv');c=pd.read_csv(P/'model_comparison.csv');b=joblib.load(P/'model_artifact.joblib')
assert len(r)==5026 and r['Survey ResponseID'].is_unique
assert r[['Recency','Frequency','Monetary']].notna().all().all()
assert sum(s.customers)==len(r)
assert abs(sum(s.total_spend)-r.Monetary.sum())<.01
assert set(b['label_map'].values())==set(s.Segment)
x=np.log1p(r[['Recency','Frequency','Monetary']].to_numpy());z=b['scaler'].transform(x)*np.asarray(b['weights'])
pred=b['model'].predict(z)
from sklearn.metrics import adjusted_rand_score
assert adjusted_rand_score(pred,r.cluster)==1
assert (c[(c.features=='balanced')&(c.k==2)].silhouette.iloc[0]>.38)
print('PASS: table integrity, sum reconciliation, model artifact, predicted assignments, comparison results')
