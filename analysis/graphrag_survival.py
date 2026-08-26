import pandas as pd, json, gzip, ast, re, datetime
from collections import defaultdict
OUT="/scratch/mengaoz/graphrag-pilot/output"
EB="/scratch/mengaoz/eval_bundle_v3_2026-05-21"

def pdate(s):
    if not s: return None
    s=str(s)[:10]
    try: return datetime.datetime.strptime(s,"%Y-%m-%d").date()
    except: return None

qf=f"{EB}/questions/questions_v3_alive_cap50.jsonl.gz"
gold={}
for line in gzip.open(qf,"rt"):
    q=json.loads(line)
    for t in q.get("gt",[]):
        if not isinstance(t,dict): continue
        d=pdate(t.get("anchor_date"))
        if d is None: continue
        key=(t.get("firm_ticker"),t.get("event_type"),t.get("anchor_date"))
        titles=set(c.get("article_title") for c in (t.get("golden_chunks") or []) if c.get("article_title"))
        if key in gold: gold[key][3].update(titles)
        else: gold[key]=[d,t.get("firm_ticker"),t.get("event_type"),set(titles)]
print("unique gold events:",len(gold))

d=pd.read_parquet(f"{OUT}/documents.parquet", columns=["title","text_unit_ids","raw_data"])
title2tus={}; tk2names=defaultdict(set)
def norm_name(n):
    if not n: return ""
    n=re.sub(r"[^A-Za-z0-9 &]"," ",str(n)).upper()
    for suf in [" CORPORATION"," CORP"," INCORPORATED"," INC"," COMPANY"," CO"," LTD"," LIMITED"," PLC"," LLC"," GROUP"," HOLDINGS"," HOLDING"]:
        if n.endswith(suf): n=n[:-len(suf)]
    return n.strip()
for _,r in d.iterrows():
    tus=r["text_unit_ids"]; tus=ast.literal_eval(tus) if isinstance(tus,str) else list(tus)
    title2tus.setdefault(r["title"],set()).update(tus)
    rd=r["raw_data"]; rd=ast.literal_eval(rd) if isinstance(rd,str) else rd
    for tkk,nm in [(rd.get("ticker"),rd.get("company_name")),(rd.get("article_primary_ticker"),rd.get("article_primary_company_name"))]:
        if tkk and nm: tk2names[tkk].add(norm_name(nm))

c=pd.read_parquet(f"{OUT}/covariates.parquet", columns=["subject_id","start_date","end_date","text_unit_id"])
tu2cov=defaultdict(list)
for _,r in c.iterrows():
    tu2cov[r["text_unit_id"]].append((pdate(r["start_date"]),pdate(r["end_date"]),str(r["subject_id"]).upper()))
print("covariate text_units:",len(tu2cov))
ent=pd.read_parquet(f"{OUT}/entities.parquet", columns=["title","text_unit_ids"])
tu2ent=defaultdict(set)
for _,r in ent.iterrows():
    tus=r["text_unit_ids"]; tus=ast.literal_eval(tus) if isinstance(tus,str) else list(tus)
    for u in tus: tu2ent[u].add(str(r["title"]).upper())
print("entity text_units:",len(tu2ent))


comm=pd.read_parquet(f"{OUT}/communities.parquet", columns=["community","text_unit_ids"])
tu2comm=defaultdict(set)
for _,r in comm.iterrows():
    tus=r["text_unit_ids"]; tus=ast.literal_eval(tus) if isinstance(tus,str) else list(tus)
    for u in tus: tu2comm[u].add(r["community"])
cr=pd.read_parquet(f"{OUT}/community_reports.parquet", columns=["community","full_content"])
comm2txt={r["community"]: str(r["full_content"]).upper() for _,r in cr.iterrows()}
print("communities:",len(tu2comm),"reports:",len(comm2txt))

import calendar
def date_variants(dt):
    M=calendar.month_name; A=calendar.month_abbr
    y,m,da=dt.year,dt.month,dt.day
    return [dt.isoformat(), "%s %d, %d"%(M[m].upper(),da,y), "%s %d, %d"%(A[m].upper(),da,y), "%d %s %d"%(da,M[m].upper(),y), "%s %d"%(M[m].upper(),y)]

tot=ext_date=sum_date=ext_ent=sum_ent=0
per=defaultdict(lambda:[0,0,0,0,0])
for (tk,et,ds),(dt,_,_,titles) in gold.items():
    tus=set()
    for ti in titles: tus|=title2tus.get(ti,set())
    if not tus: continue
    tot+=1; per[et][0]+=1
    names=tk2names.get(tk,set())
    covs=[cc for u in tus for cc in tu2cov.get(u,[])]
    eD=any((sd and abs((sd-dt).days)<=7) or (ed and abs((ed-dt).days)<=7) for sd,ed,_ in covs)
    subs=" | ".join(s for _,_,s in covs)
    ents=" | ".join(t for u in tus for t in tu2ent.get(u,set()))
    pool=subs+" | "+ents
    eE=any(n and n in pool for n in names)
    comms=set()
    for u in tus: comms|=tu2comm.get(u,set())
    rep=" ".join(comm2txt.get(cm,"") for cm in comms)
    dv=date_variants(dt)
    sD=any(v in rep for v in dv)
    sE=any(n and n in rep for n in names)
    ext_date+=eD; sum_date+=sD; ext_ent+=eE; sum_ent+=sE
    per[et][1]+=eD; per[et][2]+=sD; per[et][3]+=eE; per[et][4]+=sE

def pct(a,b): return "%.1f%%"%(100.0*a/b) if b else "-"
print("\n==== VALUE SURVIVAL (n=%d gold events matched to indexed articles) ===="%tot)
print("DATE   extraction(covariate +/-7d): %s  ->  community report verbatim (lower bound): %s"%(pct(ext_date,tot),pct(sum_date,tot)))
print("ENTITY extraction(entity subject) : %s  ->  community report: %s"%(pct(ext_ent,tot),pct(sum_ent,tot)))
print("\n-- by event type --")
print("%-16s%5s%9s%9s%9s%9s"%("etype","n","extDATE","sumDATE","extENT","sumENT"))
for et,v in sorted(per.items(),key=lambda x:-x[1][0]):
    n,a,b,cc,e=v
    print("%-16s%5d%9s%9s%9s%9s"%(et,n,pct(a,n),pct(b,n),pct(cc,n),pct(e,n)))
