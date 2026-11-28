"""Deterministic synthetic telecom business simulation; no real customer data."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 20261104
NUMERIC = ["tenure_months", "monthly_fee", "data_gb", "complaints_90d", "late_payments_90d", "usage_drop_pct", "outage_hours_30d"]
CATEGORICAL = ["contract_type", "region", "plan"]
FEATURES = NUMERIC + CATEGORICAL
THRESHOLD_DEFAULT = .15


def generate_data(n=16000, seed=SEED):
    """Synthetic features and outcomes; labels generated from hidden risk mechanism.

    Each observation is a simulated snapshot; customer_ids are unique and not model features.
    Labels refer to churn in the NEXT 90 days; events modify snapshots, not past outcomes.
    """
    r = np.random.default_rng(seed)
    tenure = r.integers(1, 97, n)
    monthly = r.uniform(55_000, 220_000, n).round(0)
    data = r.gamma(3.0, 8.0, n).round(1)
    complaints = np.clip(r.poisson(0.46, n), 0, 6)
    late = np.clip(r.poisson(.32, n), 0, 5)
    usage_drop = np.clip(r.beta(1.5, 5, n) * 100, 0, 95).round(1)
    outage = np.clip(r.exponential(2.4, n), 0, 24).round(1)
    contract = r.choice(["Mensual", "Anual", "Bianual"], n, p=[.47,.38,.15])
    region = r.choice(["Norte", "Centro", "Sur", "Occidente"], n)
    plan = r.choice(["Esencial", "Plus", "Premium"], n, p=[.45,.39,.16])
    months = r.integers(0, 18, n)
    date = pd.to_datetime('2024-01-01') + pd.to_timedelta(months * 30, unit='D')
    latent = (-3.0 + 1.0 * (contract == "Mensual") + .50 * (contract == "Anual")
              + .33 * complaints + .25 * late + .015 * usage_drop + .055*outage
              - .012*tenure + .15*(plan == "Esencial") + .003*months
              + r.normal(0,.12,n))
    p = 1/(1+np.exp(-latent))
    y = r.binomial(1,p)
    df = pd.DataFrame({"customer_id": [f"CLI-{i+1:06d}" for i in range(n)],
        "snapshot_date":date,"tenure_months":tenure,"monthly_fee":monthly,"data_gb":data,
        "complaints_90d":complaints,"late_payments_90d":late,"usage_drop_pct":usage_drop,
        "outage_hours_30d":outage,"contract_type":contract,"region":region,"plan":plan,
        "churn_next_90d":y})
    # Known data-quality defect: a small set of gaps; simulation's true mechanism uses original data.
    df.loc[r.choice(n, size=int(.025*n), replace=False),"data_gb"] = np.nan
    df.loc[r.choice(n, size=int(.012*n), replace=False),"monthly_fee"] = np.nan
    return df.sort_values(["snapshot_date","customer_id"]).reset_index(drop=True)


def split_temporal(df):
    """Time-ordered split prevents random mixing of earlier/later snapshots."""
    m1, m2 = int(len(df)*.70), int(len(df)*.85)
    return df.iloc[:m1].copy(), df.iloc[m1:m2].copy(), df.iloc[m2:].copy()


def model_pipeline(model):
    return Pipeline([("prep",ColumnTransformer([
        ("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUMERIC),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
                        ("hot",OneHotEncoder(handle_unknown="ignore"))]),CATEGORICAL)])),("model",model)])


@lru_cache(maxsize=1)
def experiment():
    df = generate_data()
    train, valid, test = split_temporal(df)
    models = {
       "Regresión logística": model_pipeline(LogisticRegression(max_iter=500,random_state=SEED)),
       "Random Forest": model_pipeline(RandomForestClassifier(n_estimators=85,max_depth=9,min_samples_leaf=12,n_jobs=1,random_state=SEED))
    }
    for mdl in models.values():
        mdl.fit(train[FEATURES],train["churn_next_90d"])
    # Baseline: score based on simple transparent operational heuristic, scaled to [0,1].
    def score_rules(frame):
        s = .13 + .23*(frame["contract_type"]=="Mensual").to_numpy() \
            + .15*(frame["complaints_90d"]>=2).to_numpy() \
            + .17*(frame["usage_drop_pct"]>=25).to_numpy() \
            + .13*(frame["late_payments_90d"]>=2).to_numpy() \
            + .13*(frame["outage_hours_30d"]>=8).to_numpy()
        return np.clip(s,.01,.98)
    rule_calibration=IsotonicRegression(out_of_bounds="clip",y_min=0,y_max=1)
    rule_calibration.fit(score_rules(valid),valid["churn_next_90d"])
    return {"df":df,"train":train,"valid":valid,"test":test,"models":models,
            "rule_score":lambda frame:rule_calibration.predict(score_rules(frame))}


def predict_scores(frame, name="Regresión logística"):
    exp=experiment()
    if name == "Reglas de negocio":return exp["rule_score"](frame)
    return exp["models"][name].predict_proba(frame[FEATURES])[:,1]


def metrics(y,score,threshold=.5):
    y=np.asarray(y,dtype=int);score=np.asarray(score,dtype=float)
    pred=(score>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),
        "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
        "auc":float(roc_auc_score(y,score)) if len(set(y))==2 else float('nan'),
        "TP":int(tp),"TN":int(tn),"FP":int(fp),"FN":int(fn),"positivos":int(pred.sum())}


def select_interventions(scores, fee, threshold=.15, capacity=300, budget=12_000_000, contact_cost=25_000):
    """Allocate contacts to highest risk first, respecting threshold, capacity and budget.

    fee is accepted only to enforce length pairing; economics computes values separately.
    """
    scores=np.asarray(scores,dtype=float)
    if len(scores)!=len(fee):raise ValueError("Scores y clientes no coinciden")
    if not (0 <= threshold <= 1) or capacity < 0 or budget < 0 or contact_cost <= 0:
        raise ValueError("Parámetros de política inválidos")
    k=min(int(capacity),int(budget//contact_cost))
    eligible=np.flatnonzero(scores>=threshold)
    eligible=eligible[np.argsort(-scores[eligible],kind="stable")]
    ids=eligible[:k]
    chosen=np.zeros(len(scores),dtype=bool);chosen[ids]=True
    return chosen


def business_case(scores,fees,selected,contact_cost=25_000,success_assumption=.20,
                  contribution_months=6,margin_fraction=.45,architecture_cost=3_000_000):
    """Scenario, NOT causal inference. Intervention effect fraction among potential churners is assumed.

    This is an illustrative expectation, not observed retention or validated uplift.
    """
    scores=np.asarray(scores,dtype=float); fees=np.asarray(fees,dtype=float);selected=np.asarray(selected,dtype=bool)
    if not(len(scores)==len(fees)==len(selected)):raise ValueError("Longitudes incompatibles")
    if not (0<=success_assumption<=1 and 0<=margin_fraction<=1 and contribution_months>=0
            and contact_cost>=0 and architecture_cost>=0):raise ValueError("Supuestos económicos inválidos")
    fees=np.nan_to_num(fees,nan=float(np.nanmedian(fees)) if np.isfinite(fees).any() else 0.)
    preserved=float((scores[selected]*success_assumption).sum())
    contribution=float((scores[selected]*success_assumption*fees[selected]*margin_fraction*contribution_months).sum())
    campaign_cost=float(selected.sum()*contact_cost)
    total_cost=campaign_cost+architecture_cost
    net=contribution-total_cost
    return {"contacts":int(selected.sum()),"expected_prevented_churn":preserved,
            "projected_contribution":contribution,"campaign_cost":campaign_cost,
            "architecture_cost":float(architecture_cost),"total_cost":total_cost,"net_projected":net,
            "roi_pct":100*net/total_cost if total_cost>0 else None,
            "break_even_effectiveness":float(total_cost / (contribution/success_assumption))
                if success_assumption>0 and contribution>0 else None}


def event_update(row,event_type):
    """Return new model-feature snapshot (outcome label unchanged), one event."""
    if event_type not in ["Reclamación", "Caída del servicio", "Pago tardío", "Recuperación del consumo"]:
        raise ValueError("Evento no soportado")
    updated=row.copy()
    if event_type=="Reclamación":updated["complaints_90d"]=int(updated["complaints_90d"])+2
    elif event_type=="Caída del servicio":updated["outage_hours_30d"]=float(updated["outage_hours_30d"])+12
    elif event_type=="Pago tardío":updated["late_payments_90d"]=int(updated["late_payments_90d"])+2
    elif event_type=="Recuperación del consumo":updated["usage_drop_pct"]=max(0,float(updated["usage_drop_pct"])-25)
    return updated


def dataset_quality(df):
    return {"registros":int(len(df)),"nulos":int(df[FEATURES].isna().sum().sum()),
            "duplicados_id":int(df.customer_id.duplicated().sum()),
            "tasa_churn_90d":float(df.churn_next_90d.mean()),
            "fecha_min":str(df.snapshot_date.min().date()),"fecha_max":str(df.snapshot_date.max().date())}
