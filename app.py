"""Retail Intelligence AI - RFM segment decision-support app.
Run: streamlit run app.py
Uses real archived customer segment analysis. Gemini optional via GEMINI_API_KEY secret.
"""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="Retail Intelligence AI | RFM Segments", page_icon="🛍️", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 1.8rem; max-width: 1250px;}
[data-testid="stMetricValue"] {font-size: 1.65rem;}
.small-note {font-size: 0.9rem; color: #64748b;}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    customers=pd.read_csv(HERE/'customer_segments.csv')
    segments=pd.read_csv(HERE/'segment_summary.csv')
    comparisons=pd.read_csv(HERE/'model_comparison.csv')
    with open(HERE/'analysis_results.json') as f: audit=json.load(f)
    return customers,segments,comparisons,audit

@st.cache_resource
def load_model():
    return joblib.load(HERE/'model_artifact.joblib')

customers,segments,comparisons,audit=load_data()
bundle=load_model()
segment_names={'Segment 1':'Frequent, higher-spending purchasers','Segment 2':'Less-frequent, lower-spending purchasers'}

def display_seg(s): return f"{s}: {segment_names.get(s,'')}"

def metric_table():
    t=segments[['Segment','customers','share_pct','recency_median','frequency_median','monetary_median','spend_pct']].copy()
    t.columns=['Segment','Customers','Customer share (%)','Median recency (days)','Median purchase days','Median spend ($)','Observed spend share (%)']
    return t.round(1)

def grounded_answer(question):
    q=question.lower()
    a=segments.set_index('Segment')
    if any(x in q for x in ['limit','risk','caution','old','represent']):
        return 'This is historical survey-linked purchase data from 2018–2022. The dataset has no order IDs, marketing response labels, customer acquisition costs, or campaign outcomes. These segments describe observed purchasing patterns and cannot establish marketing causal impact or 2026 customer behavior.'
    if any(x in q for x in ['duplicate','dedup','clean']):
        return f"Within the 2018–2022 period, {audit['full_eight_duplicates']:,} rows exactly match on all eight source fields. They are retained because purchase-line duplication cannot be established without order identifiers. Removing all matching rows in a sensitivity scenario changes observed spend by {audit['full_dedup_spend_change_pct']:.2f}% and produces an adjusted Rand index of {audit['dedup_cluster_ARI']:.3f} versus the main grouping."
    if any(x in q for x in ['lower','inactive','reengage','re-engage','retention','at risk']):
        v=a.loc['Segment 2']
        return f"Segment 2 has {int(v.customers):,} customers ({v.share_pct:.1f}%), a median recency of {v.recency_median:g} days, {v.frequency_median:g} purchase days, and ${v.monetary_median:,.0f} median observed spend. This group is a reasonable candidate for an exploratory low-cost re-engagement test. The data do not demonstrate that these customers are about to churn or would respond to a campaign."
    if any(x in q for x in ['high','loyal','spend','value','frequent']):
        v=a.loc['Segment 1']
        return f"Segment 1 includes {int(v.customers):,} customers ({v.share_pct:.1f}%), with median observed spend ${v.monetary_median:,.0f}, median {v.frequency_median:g} distinct purchase days and median recency {v.recency_median:g} days. They represent {v.spend_pct:.1f}% of observed item spend. Consider a low-cost loyalty or feedback pilot; observed past spend does not establish profit or lifetime value."
    if any(x in q for x in ['model','silhouette','cluster','k-means','kmeans','performance','why two']):
        return f"The selected two-cluster K-means solution uses log1p-transformed, standardized RFM features, with correlated Frequency and Monetary contributions each weighted at 1/sqrt(2). Sample silhouette is {audit['selected_silhouette']:.3f}; average multi-seed ARI is {audit['selected_stability_ARI']:.3f}. K=2 was selected for stronger separation and stable, interpretable groups. This evaluates structure, not marketing uplift."
    return (f"There are {len(customers):,} sampled customers grouped into two segments. Segment 1 has {int(a.loc['Segment 1','customers']):,} more frequent/higher-spending buyers; Segment 2 has {int(a.loc['Segment 2','customers']):,} lower-activity buyers. Ask about segment spending, re-engagement, the clustering method, or data limitations. All figures come from the computed historical analysis.")

def verified_context():
    return json.dumps({'question':st.session_state.get('last_question',''), 'segmentation':segments.round(3).to_dict(orient='records'), 'model_evaluation':{'selected_k':audit['chosen_k'],'silhouette':audit['selected_silhouette'],'multiseed_ARI':audit['selected_stability_ARI']},'limitations':['2018–2022 historical survey sample','no order ID or response labels','no causal marketing evaluation','item spend not profit']},default=str)

def optional_ai_answer(question):
    try:
        key=st.secrets.get('GEMINI_API_KEY',os.getenv('GEMINI_API_KEY',''))
    except Exception:
        key=os.getenv('GEMINI_API_KEY','')
    if not key:
        return grounded_answer(question), 'Local evidence-based assistant (no API key needed)'
    try:
        from google import genai
        client=genai.Client(api_key=key)
        prompt=("You are a marketing analyst for a historical RFM clustering study. Answer using ONLY the JSON evidence given. Never invent numbers. Clearly label candidate tactics as untested hypotheses, not verified uplift. Avoid personal data. Briefly cite relevant figures and limitations. If unknown say so.\nEVIDENCE:\n"+verified_context()+"\nQUESTION:\n"+question)
        answer=client.models.generate_content(model='gemini-2.5-flash',contents=prompt)
        return answer.text or grounded_answer(question), 'Gemini API (aggregated evidence only)'
    except Exception as e:
        return grounded_answer(question), 'Local assistant (AI service unavailable)'

st.title('Retail Intelligence AI')
st.caption('Customer segmentation & marketing decision support | historical Amazon purchase study, 2018–2022')
st.info('This application describes historical survey-linked purchase behavior. It does not predict churn, measure campaign uplift, or represent current Amazon customers.',icon='ℹ️')

tab1,tab2,tab3,tab4,tab5=st.tabs(['📊 Overview','🧩 Segment explorer','🔎 Customer / simulator','💬 Marketing advisor','🧪 Model audit'])

with tab1:
    a,b,c,d=st.columns(4)
    a.metric('Customers',f'{len(customers):,}')
    b.metric('Observed item spend',f"${customers.Monetary.sum()/1e6:,.2f}M")
    c.metric('Segments',str(len(segments)))
    d.metric('Sample silhouette',f"{audit['selected_silhouette']:.3f}")
    left,right=st.columns([1,1])
    with left:
        fig=px.pie(segments,values='customers',names='Segment',hole=.53,title='Customer share by segment',color='Segment',color_discrete_map={'Segment 1':'#2563eb','Segment 2':'#14b8a6'})
        st.plotly_chart(fig,use_container_width=True)
    with right:
        fig=px.bar(segments,x='Segment',y='spend_pct',color='Segment',title='Share of observed item spend (%)',text='spend_pct',color_discrete_map={'Segment 1':'#2563eb','Segment 2':'#14b8a6'})
        fig.update_traces(texttemplate='%{text:.1f}%',textposition='outside')
        fig.update_layout(showlegend=False,yaxis_range=[0,105],yaxis_title='Share (%)')
        st.plotly_chart(fig,use_container_width=True)
    st.subheader('Business interpretation')
    st.markdown('**Segment 1:** More frequent and higher-spending buyers; explore loyalty engagement.  **Segment 2:** Less frequent and lower-spending buyers; explore a controlled re-engagement pilot. Neither is a validated response or churn segment.')

with tab2:
    st.subheader('Compare observed customer groups')
    st.dataframe(metric_table(),hide_index=True,use_container_width=True)
    metric=st.selectbox('Compare segments by', ['Recency','Frequency','Monetary'])
    fig=px.box(customers,x='Segment',y=metric,color='Segment',points=False,title=f'{metric} distribution within each segment',color_discrete_map={'Segment 1':'#2563eb','Segment 2':'#14b8a6'})
    if metric=='Monetary': fig.update_yaxes(tickprefix='$')
    st.plotly_chart(fig,use_container_width=True)
    st.caption('Whiskers are statistical summaries, not evidence that unusual customers are invalid. Interpretation is descriptive.')

with tab3:
    st.subheader('Customer lookup')
    picked=st.selectbox('Choose an anonymized customer ID',customers['Survey ResponseID'].sort_values().tolist())
    row=customers.set_index('Survey ResponseID').loc[picked]
    m1,m2,m3,m4=st.columns(4)
    m1.metric('Segment',row.Segment)
    m2.metric('Recency',f'{row.Recency:.0f} days')
    m3.metric('Purchase days',f'{row.Frequency:.0f}')
    m4.metric('Observed item spend',f'${row.Monetary:,.2f}')
    st.divider()
    st.subheader('What-if segment assignment')
    st.caption('Illustrative assignment from the trained K-means model. The model does not predict changes caused by marketing campaigns.')
    c1,c2,c3=st.columns(3)
    r=c1.number_input('Recency (days)',min_value=0,max_value=2000,value=20)
    f=c2.number_input('Purchase days',min_value=1,max_value=2000,value=112)
    m=c3.number_input('Observed spend ($)',min_value=0.01,max_value=200000.0,value=5588.62,step=100.0)
    v=np.log1p(np.array([[r,f,m]],dtype=float))
    z=bundle['scaler'].transform(v)*np.asarray(bundle['weights'])
    cid=int(bundle['model'].predict(z)[0]); segment=bundle['label_map'][cid]
    st.success(f"Illustrative model assignment: **{display_seg(segment)}**")
    st.caption('A what-if input is an illustrative feature profile, not a forecast of a customer response.')

with tab4:
    st.subheader('Ask the marketing advisor')
    st.write('Ask about segment behavior, strategy hypotheses, model choices, or limitations. The response uses computed segment-level evidence.')
    starter=st.selectbox('Example prompts',['Choose a question...','Which segment should we consider for re-engagement?','Which segment accounts for the most observed spend?','Why are there only two clusters?','How did you handle possible duplicate records?','What can we not conclude from these data?'])
    user_question=st.text_input('Your question',value='' if starter=='Choose a question...' else starter)
    if st.button('Generate grounded answer',type='primary'):
        if not user_question.strip(): st.warning('Enter a question first.')
        else:
            st.session_state['last_question']=user_question
            with st.spinner('Preparing response...'):
                answer, engine=optional_ai_answer(user_question)
            st.markdown(answer)
            st.caption(f'Answer engine: {engine}. Only aggregate statistics are passed to the external AI service if connected.')
    st.markdown('**Example decision use:** Compare Segment 2 with Segment 1, propose a low-cost pilot, and specify how to measure the actual impact in a future controlled test.')

with tab5:
    st.subheader('Model adequacy and sensitivity checks')
    st.write('One method: unsupervised K-means clustering. Compared values of K=2–8, alternative feature weighting, and a two-feature sensitivity specification.')
    st.dataframe(comparisons.sort_values(['features','k']),hide_index=True,use_container_width=True)
    fig=px.line(comparisons,x='k',y='silhouette',color='features',markers=True,title='Model separation by K and feature design')
    st.plotly_chart(fig,use_container_width=True)
    st.markdown(f"**Chosen model:** K={audit['chosen_k']}, silhouette={audit['selected_silhouette']:.3f}; multi-seed ARI={audit['selected_stability_ARI']:.3f}. **Duplicate sensitivity:** {audit['full_eight_duplicates']:,} exact full-record matches; removing them would lower observed spend by {audit['full_dedup_spend_change_pct']:.2f}% and yields an assignment ARI of {audit['dedup_cluster_ARI']:.3f}.")
    st.markdown('**Frequency–Monetary relationship:** Pearson correlation is 0.891 in raw RFM. The primary model uses `log1p`, z-scoring, and a 0.7071 weight on each of Frequency and Monetary to reduce double emphasis. Alternative specifications are displayed for sensitivity, not treated as additional analytics approaches.')
    st.warning('Duplicate status remains uncertain without unique order-line identifiers. The primary analysis preserves source rows; exact-full-row deletion is a scenario, not confirmed correction.')
    st.caption('Silhouette is sampled from up to 2,200 customers with random_state=42. Stability ARI compares independent K-means initializations, not future customer behavior or causal accuracy.')

st.divider()
st.caption('QM 389 Individual Project | Data: Open E-commerce 1.0 Amazon Purchases | Research window: Jan 2018–Dec 2022 | Not affiliated with Amazon.')
