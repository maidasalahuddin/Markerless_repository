# =============================================================================
# R3 — Within-fold feature screening check (Reviewer 1 Comment 3; Reviewer 2 Comment 1)
# Purpose : The original pipeline screened the 165 pose features once per dataset
#           (<=20% missing, >=100 finite values, SD > 1e-8; anthropometric descriptors
#           and frame count excluded by rule), using every analysed participant:
#           MobiPhysio = 839 strict videos; REHAB24-6 = 1,846 strict camera-view rows
#           (as in Section 02 of the original notebook, FEATURE_TECHNICAL_QC.csv).
#           This cell re-applies the same outcome-independent rule inside each
#           outer TRAINING partition only, and reports whether the retained set
#           differs from the published 147 features in any fold.
# Inputs  : MOBIPHYSIO_FEATURES_ALL.csv, REHAB24_6_REPETITION_VIEW_FEATURES_ALL.csv,
#           MOBIPHYSIO_PRIMARY_TASK.csv, REHAB24_6_PRIMARY_TASK.csv,
#           MOBIPHYSIO_GROUPKFOLD_5_SPLITS.csv, REHAB24_6_LOSO_SPLITS.csv
# Outputs : results/R3_WITHIN_FOLD_SCREENING.csv, results/R3_WITHIN_FOLD_SCREENING_QA.json
# Note    : The cross-dataset "shared" condition for a fold of dataset A is evaluated
#           on the full other dataset B, which contains none of A's participants,
#           so no held-out information from A enters the screen.
# =============================================================================
import json, os, sys, hashlib
import numpy as np, pandas as pd

BASE = sys.argv[1] if len(sys.argv) > 1 else "."
RES = os.path.join(BASE, "results"); os.makedirs(RES, exist_ok=True)
P = lambda f: os.path.join(BASE, f)

MISS_MAX, NFIN_MIN, SD_MIN = 0.20, 100, 1e-8
RULE_EXCLUDED = {"anthropometry__median_torso_m", "anthropometry__torso_cv", "temporal__frame_count"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

# ---- load --------------------------------------------------------------------
mobi_all  = pd.read_csv(P("MOBIPHYSIO_FEATURES_ALL.csv"))
rehab_vw  = pd.read_csv(P("REHAB24_6_REPETITION_VIEW_FEATURES_ALL.csv"))
mobi_task = pd.read_csv(P("MOBIPHYSIO_PRIMARY_TASK.csv"))
rehab_task= pd.read_csv(P("REHAB24_6_PRIMARY_TASK.csv"))
mobi_spl  = pd.read_csv(P("MOBIPHYSIO_GROUPKFOLD_5_SPLITS.csv"))
rehab_spl = pd.read_csv(P("REHAB24_6_LOSO_SPLITS.csv"))

FEATS = [c for c in mobi_all.columns if "__" in c]
F147  = [c for c in mobi_task.columns if "__" in c]
assert len(FEATS) == 165, f"expected 165 candidate features, got {len(FEATS)}"
assert len(F147) == 147, f"expected 147 published features, got {len(F147)}"
assert F147 == [c for c in rehab_task.columns if "__" in c], "feature order differs between task tables"

# ---- rebuild analysis matrices with all 165 candidates -----------------------
mobi = mobi_all[mobi_all.source_id.isin(mobi_task.source_id)].set_index("source_id").loc[mobi_task.source_id]
assert len(mobi) == 839, "MobiPhysio strict cohort should have 839 videos"
rehab_vw["rep_key"] = rehab_vw.sample_id.str.rsplit("|", n=1).str[0]
elig = rehab_vw[rehab_vw.rep_key.isin(rehab_task.sample_id) & (rehab_vw.strict_eligible == True)]
rehab = elig.groupby("rep_key")[FEATS].mean().loc[rehab_task.sample_id]
assert len(rehab) == 1071, "REHAB24-6 strict cohort should have 1071 repetitions"
rehab_views = rehab_vw[rehab_vw.strict_eligible == True].copy()   # screening rows (original procedure)
assert len(rehab_views) == 1846, "REHAB24-6 strict view rows should be 1846"

# reproduction gate: rebuilt matrices must equal the published task tables
for name, rebuilt, pub in [("MobiPhysio", mobi[F147].values, mobi_task[F147].values),
                           ("REHAB24-6", rehab[F147].values, rehab_task[F147].values)]:
    a, b = rebuilt.astype(float), pub.astype(float)
    ok = (np.abs(a - b) < 1e-6) | (np.isnan(a) & np.isnan(b))
    assert ok.all(), f"{name}: rebuilt features do not reproduce the published task table"

def passes(df):
    x = df[FEATS].apply(pd.to_numeric, errors="coerce")
    fin = np.isfinite(x)
    miss = 1 - fin.mean()
    nfin = fin.sum()
    sd = x.where(fin).std()
    ok = (miss <= MISS_MAX) & (nfin >= NFIN_MIN) & (sd > SD_MIN)
    ok[list(RULE_EXCLUDED)] = False
    return ok, miss

# ---- global screen (original procedure) --------------------------------------
ok_m, miss_m = passes(mobi); ok_r, miss_r = passes(rehab_views)
glob = set(ok_m[ok_m & ok_r].index)
assert glob == set(F147), f"global screen did not reproduce the 147 features: diff={sorted(glob ^ set(F147))}"

# ---- within-fold screens ------------------------------------------------------
rows = []
mobi_fold = mobi_spl.set_index("sample_id").loc[mobi_task.source_id, "fold"].values
for k in sorted(np.unique(mobi_fold)):
    tr = mobi.iloc[np.where(mobi_fold != k)[0]]
    ok_tr, miss_tr = passes(tr)
    s = set(ok_tr[ok_tr & ok_r].index)
    rows.append(dict(dataset="MobiPhysio", outer_fold=int(k), n_train=len(tr),
                     n_train_participants=len(set(mobi_task.participant_id.values[mobi_fold != k])),
                     n_retained=len(s), added=";".join(sorted(s - set(F147))), dropped=";".join(sorted(set(F147) - s)),
                     identical=s == set(F147),
                     max_missing_retained=float(miss_tr[list(s)].max()),
                     min_missing_excluded_nonrule=float(miss_tr[[f for f in FEATS if f not in s and f not in RULE_EXCLUDED]].min())))
rehab_fold = rehab_spl.set_index("sample_id").loc[rehab_task.sample_id, "loso_fold"].values
held_out = rehab_spl.groupby("loso_fold").person_id.first().to_dict()
for k in sorted(np.unique(rehab_fold)):
    tr = rehab_views[rehab_views.person_id != held_out[k]]
    ok_tr, miss_tr = passes(tr)
    s = set(ok_tr[ok_tr & ok_m].index)
    rows.append(dict(dataset="REHAB24-6", outer_fold=int(k), n_train=len(tr),
                     n_train_participants=int(tr.person_id.nunique()),
                     n_retained=len(s), added=";".join(sorted(s - set(F147))), dropped=";".join(sorted(set(F147) - s)),
                     identical=s == set(F147),
                     max_missing_retained=float(miss_tr[list(s)].max()),
                     min_missing_excluded_nonrule=float(miss_tr[[f for f in FEATS if f not in s and f not in RULE_EXCLUDED]].min())))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "R3_WITHIN_FOLD_SCREENING.csv"), index=False)

# per-feature margin to the 20% threshold in the full cohorts (for the response letter)
margin = pd.DataFrame({"missing_mobi_839": miss_m, "missing_rehab_1846_views": miss_r,
                       "retained": [f in F147 for f in FEATS]})
margin.to_csv(os.path.join(RES, "R3_FEATURE_MISSINGNESS_FULL_COHORTS.csv"))

qa = dict(n_candidates=len(FEATS), n_published=len(F147), global_reproduced=True,
          n_folds=len(out), folds_identical=int(out.identical.sum()),
          mobi_max_missing_retained_any_fold=float(out[out.dataset=="MobiPhysio"].max_missing_retained.max()),
          rehab_max_missing_retained_any_fold=float(out[out.dataset=="REHAB24-6"].max_missing_retained.max()),
          min_missing_excluded_any_fold=float(out.min_missing_excluded_nonrule.min()),
          input_sha256={f: sha(P(f)) for f in ["MOBIPHYSIO_FEATURES_ALL.csv","REHAB24_6_REPETITION_VIEW_FEATURES_ALL.csv",
                                               "MOBIPHYSIO_PRIMARY_TASK.csv","REHAB24_6_PRIMARY_TASK.csv"]})
json.dump(qa, open(os.path.join(RES, "R3_WITHIN_FOLD_SCREENING_QA.json"), "w"), indent=2)

print("=== QA SUMMARY ===")
print(f"Candidates {len(FEATS)}; published set {len(F147)}; global screen reproduced: True")
print(out[["dataset","outer_fold","n_train","n_train_participants","n_retained","identical","max_missing_retained","min_missing_excluded_nonrule"]].to_string(index=False))
print(f"Folds with identical feature set: {qa['folds_identical']}/{qa['n_folds']}")
if qa["folds_identical"] != qa["n_folds"]:
    print("WARNING: feature set differs in some folds -> models must be re-run with fold-specific sets")
