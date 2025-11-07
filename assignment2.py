import os, re, random, csv, math
from collections import defaultdict
from typing import List, Tuple, Dict
import pandas as pd
from ortools.sat.python import cp_model

NUM_CLASSES = 6
CLASS_SIZES = [34, 34, 33, 33, 33, 33]  

# 균등 분배 허용치(±)
TOL_GENDER = 1
TOL_PIANO  = 1
TOL_TRUANT = 1
TOL_SPORT  = 1

# 전년도 학급/클럽 상한 계산 시 여유 버퍼(+1)
CAP_BUFFER = 1

# 점수 균형 목적 가중치
W_SPREAD = 1000
W_ABSDEV = 1

# 입력 파일 후보 (있으면 순서대로 사용)
MAIN_CSV_CAND = ["학급반편성CSP 문제 입력파일.csv"]
EXTRA_CSV     = "추가과제파일.csv"

# 출력 파일
ASSIGN_OUT  = "assignments.csv"
SUMMARY_OUT = "class_summary.csv"
ROSTER_OUT  = "class_roster.csv"

def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s).strip().lower()).replace("_", "")

def find_col(df: pd.DataFrame, cands, required, allow_partial=True):
    norm_map = {c: _norm(c) for c in df.columns}
    inv = {v: k for k, v in norm_map.items()}
    cc = [_norm(c) for c in cands]
    for c in cc:
        if c in inv: return inv[c]
    if allow_partial:
        for c in cc:
            for orig, normed in norm_map.items():
                if c in normed or normed in c:
                    return orig
    if required:
        raise ValueError(f"Required column not found. Tried: {cands}")
    return None

def read_csv_safely(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp949", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return pd.read_csv(path)

def split_ids(cell: str):
    if not isinstance(cell, str): return []
    parts = re.split(r"[,\s;]+", cell.strip())
    return [p for p in parts if p]

def yes(cell) -> int:
    if pd.isna(cell): return 0
    s = str(cell).strip().lower()
    return int(s in {"1","y","yes","true","t","네","예","있음","있다","o","ok","yes."})

def map_piano(text) -> int:
    t = (str(text) if not pd.isna(text) else "").lower()
    return int("piano" in t or "피아노" in t or "건반" in t or "피아" in t)

def map_sport_fast(text) -> int:
    t = (str(text) if not pd.isna(text) else "").lower()
    keys = ["run","달리","육상","축구","soccer","농구","basket","야구","baseball","댄스","dance","탁구","배드민"]
    return int(any(k in t for k in keys))


def load_data():
    chosen = None
    for cand in MAIN_CSV_CAND:
        abs_path = os.path.abspath(cand)
        print(f"[DEBUG] checking: {abs_path} isfile={os.path.isfile(cand)} isdir={os.path.isdir(cand)}")
        if os.path.isfile(cand):
            chosen = cand
            break

    if not chosen:
        here = os.getcwd()
        csvs = [f for f in os.listdir(here) if f.lower().endswith(".csv")]
        raise FileNotFoundError(
            "No input CSV found. Expected one of: "
            + ", ".join(MAIN_CSV_CAND)
            + f"\nCurrent folder: {here}\nFound CSVs here: {csvs}"
        )

    print(f"[INFO] Loading main CSV: {os.path.abspath(chosen)}")
    main = read_csv_safely(chosen)

    col_id   = find_col(main, ["id","학생id","학번","studentid","sid","student_id"], required=True)
    col_name = find_col(main, ["name","이름","학생이름"], required=False)
    col_sex  = find_col(main, ["sex","성별","gender"], required=False)
    col_score= find_col(main, ["score","점수","시험점수","입시점수"], required=True)
    col_prev = find_col(main, ["24년학급","전년도학급","작년학급","previousclass","lastyearclass","24년 학급"], required=False)
    col_club = find_col(main, ["클럽","club","부활동"], required=False)
    col_good = find_col(main, ["좋은관계","good","friends","caretaker"], required=False)
    col_bad  = find_col(main, ["나쁜관계","bad","enemies","dislike","불화"], required=False)
    col_lead = find_col(main, ["leadership","리더십","leader","리더쉽"], required=False)
    col_pian = find_col(main, ["piano","피아노"], required=False)
    col_trnt = find_col(main, ["비등교","등교거부","truancy","트루언시"], required=False)
    col_sport= find_col(main, ["운동선호","sports","sport"], required=False)

    df = pd.DataFrame()
    df["id"]    = main[col_id].astype(str)
    df["name"]  = main[col_name] if col_name else ["" for _ in range(len(main))]
    df["sex"]   = main[col_sex].astype(str) if col_sex else ["" for _ in range(len(main))]
    df["score"] = pd.to_numeric(main[col_score], errors="coerce").fillna(0).astype(int)
    df["prev"]  = main[col_prev].astype(str).fillna("") if col_prev else ["" for _ in range(len(main))]
    df["club"]  = main[col_club].astype(str).fillna("") if col_club else ["" for _ in range(len(main))]
    df["good"]  = main[col_good].astype(str).fillna("") if col_good else ["" for _ in range(len(main))]
    df["bad"]   = main[col_bad].astype(str).fillna("") if col_bad else ["" for _ in range(len(main))]
    df["lead"]  = (main[col_lead].apply(yes) if col_lead else 0)
    df["lead"]  = df["lead"].astype(int)
    df["piano"] = (main[col_pian].apply(map_piano) if col_pian else 0)
    df["truant"]= (main[col_trnt].apply(yes) if col_trnt else 0)
    df["sport"] = (main[col_sport].apply(map_sport_fast) if col_sport else 0)

    # Relationships to ID pairs
    id_list = df["id"].tolist()
    bad_pairs, good_pairs = [], []
    if col_bad:
        for i, cell in enumerate(main[col_bad].fillna("").astype(str)):
            for other in split_ids(cell):
                if other and other in id_list and other != id_list[i]:
                    a, b = sorted([id_list[i], other]); bad_pairs.append((a,b))
    if col_good:
        for i, cell in enumerate(main[col_good].fillna("").astype(str)):
            for other in split_ids(cell):
                if other and other in id_list and other != id_list[i]:
                    a, b = sorted([id_list[i], other]); good_pairs.append((a,b))
    bad_pairs  = sorted(set(bad_pairs))
    good_pairs = sorted(set(good_pairs))

    # Merge extra file (transfer/sibling)
    if os.path.isfile(EXTRA_CSV):
        extra = read_csv_safely(EXTRA_CSV)
        c_id = find_col(extra, ["id","학생id","학번","studentid","sid","student_id"], required=True)
        c_tr = find_col(extra, ["전학생","transfer","istransfer"], required=False)
        c_sib= find_col(extra, ["형제자매id","형제자매 id","형제자매","siblingid","siblings"], required=False)

        ext = pd.DataFrame({"id": extra[c_id].astype(str)})
        if c_tr:  ext["transfer"] = extra[c_tr].apply(yes)
        if c_sib: ext["sib"] = extra[c_sib].astype(str)
        df = df.merge(ext, on="id", how="left")
    else:
        df["transfer"] = 0
        df["sib"] = ""

    df["transfer"] = df["transfer"].fillna(0).astype(int)
    df["sib"] = df["sib"].fillna("")

    return df, bad_pairs, good_pairs

# ========= SOLVER =========
def solve(df: pd.DataFrame, bad_pairs_id: List[Tuple[str,str]], good_pairs_id: List[Tuple[str,str]]):
    n = len(df)
    assert sum(CLASS_SIZES) == n, f"정원 합({sum(CLASS_SIZES)}) != 학생수({n})"

    id2idx = {sid:i for i,sid in enumerate(df["id"])}
    bad_pairs = [(id2idx[a], id2idx[b]) for (a,b) in bad_pairs_id if a in id2idx and b in id2idx]
    good_pairs= [(id2idx[a], id2idx[b]) for (a,b) in good_pairs_id if a in id2idx and b in id2idx]

    # 형제자매 페어
    sib_pairs = []
    by_sib = defaultdict(list)
    for i, key in enumerate(df["sib"].astype(str).tolist()):
        if key and key.lower() not in {"", "none", "nan"}:
            by_sib[key].append(i)
    for key, idxs in by_sib.items():
        idxs.sort()
        for a in range(len(idxs)):
            for b in range(a+1, len(idxs)):
                sib_pairs.append((idxs[a], idxs[b]))

    # 전년도 학급/클럽 상한 준비
    prev_groups = defaultdict(list)
    for i, p in enumerate(df["prev"].astype(str).tolist()):
        if p and p.lower() not in {"", "none", "nan"}:
            prev_groups[p].append(i)

    club_groups = defaultdict(list)
    for i, c in enumerate(df["club"].astype(str).tolist()):
        if c and c.lower() not in {"", "none", "nan"}:
            club_groups[c].append(i)

    # 속성
    sexes = df["sex"].astype(str).str.lower().tolist()
    is_male = [int(s.startswith("m") or "boy" in s or "남" in s) for s in sexes]
    piano  = df["piano"].astype(int).tolist()
    truant = df["truant"].astype(int).tolist()
    sport  = df["sport"].astype(int).tolist()
    leader = df["lead"].astype(int).tolist()
    trans  = df["transfer"].astype(int).tolist()
    scores = df["score"].astype(int).tolist()

    total_m = sum(is_male); total_p = sum(piano); total_t = sum(truant); total_s = sum(sport)
    per_m = [round(total_m * size / n) for size in CLASS_SIZES]
    per_p = [round(total_p * size / n) for size in CLASS_SIZES]
    per_t = [round(total_t * size / n) for size in CLASS_SIZES]
    per_s = [round(total_s * size / n) for size in CLASS_SIZES]

    # 모델
    model = cp_model.CpModel()
    x = {(i,c): model.NewBoolVar(f"x_{i}_{c}") for i in range(n) for c in range(NUM_CLASSES)}
    has_tr = [model.NewBoolVar(f"has_tr_{c}") for c in range(NUM_CLASSES)]
    max_leaders = sum(leader)
    leaders_cnt = [model.NewIntVar(0, max_leaders, f"leadcnt_{c}") for c in range(NUM_CLASSES)]

    # 1) 1인1반
    for i in range(n):
        model.Add(sum(x[i,c] for c in range(NUM_CLASSES)) == 1)

    # 2) 정원
    for c, cap in enumerate(CLASS_SIZES):
        model.Add(sum(x[i,c] for i in range(n)) == cap)

    # 3) 나쁜관계 분리
    for (i,j) in bad_pairs:
        for c in range(NUM_CLASSES):
            model.Add(x[i,c] + x[j,c] <= 1)

    # 4) 좋은관계 동반
    for (i,j) in good_pairs:
        for c in range(NUM_CLASSES):
            model.Add(x[i,c] == x[j,c])

    # 5) 형제자매 동일반
    for (i,j) in sib_pairs:
        for c in range(NUM_CLASSES):
            model.Add(x[i,c] == x[j,c])

    # 6) 리더십/전학생 제약
    for c in range(NUM_CLASSES):
        model.Add(leaders_cnt[c] == sum(leader[i]*x[i,c] for i in range(n)))
        model.Add(leaders_cnt[c] >= 1)  # 각 반 최소 1 리더
        for i in range(n):
            if trans[i] == 1:
                model.Add(has_tr[c] >= x[i,c])  # 전학생 존재 플래그
        model.Add(leaders_cnt[c] >= 2).OnlyEnforceIf(has_tr[c])  # 전학생이 있으면 리더≥2

    # 7) 성별/피아노/비등교/운동 균등
    for c, cap in enumerate(CLASS_SIZES):
        mcnt = sum(is_male[i]*x[i,c] for i in range(n))
        model.Add(mcnt >= max(0, per_m[c] - TOL_GENDER))
        model.Add(mcnt <= per_m[c] + TOL_GENDER)

        pcnt = sum(piano[i]*x[i,c] for i in range(n))
        model.Add(pcnt >= max(0, per_p[c] - TOL_PIANO))
        model.Add(pcnt <= per_p[c] + TOL_PIANO)

        tcnt = sum(truant[i]*x[i,c] for i in range(n))
        model.Add(tcnt >= max(0, per_t[c] - TOL_TRUANT))
        model.Add(tcnt <= per_t[c] + TOL_TRUANT)

        scnt = sum(sport[i]*x[i,c] for i in range(n))
        model.Add(scnt >= max(0, per_s[c] - TOL_SPORT))
        model.Add(scnt <= per_s[c] + TOL_SPORT)

    # 8) 전년도 학급/클럽 분산 (상한)
    for p, idxs in prev_groups.items():
        limit = math.ceil(len(idxs)/NUM_CLASSES) + CAP_BUFFER
        for c in range(NUM_CLASSES):
            model.Add(sum(x[i,c] for i in idxs) <= limit)

    for cl, idxs in club_groups.items():
        limit = math.ceil(len(idxs)/NUM_CLASSES) + CAP_BUFFER
        for c in range(NUM_CLASSES):
            model.Add(sum(x[i,c] for i in idxs) <= limit)

    # 9) 점수 균형(소프트)
    total_score = sum(scores)
    ideal = round(total_score/NUM_CLASSES)
    max_score = max(scores) if scores else 0
    score_sum = []
    for c in range(NUM_CLASSES):
        ss = model.NewIntVar(0, n*max_score, f"score_sum_{c}")
        model.Add(ss == sum(scores[i]*x[i,c] for i in range(n)))
        score_sum.append(ss)

    u = model.NewIntVar(0, n*max_score, "u")
    l = model.NewIntVar(0, n*max_score, "l")
    for ss in score_sum:
        model.Add(ss <= u); model.Add(ss >= l)

    absdevs = []
    for c in range(NUM_CLASSES):
        dplus  = model.NewIntVar(0, n*max_score, f"dplus_{c}")
        dminus = model.NewIntVar(0, n*max_score, f"dminus_{c}")
        model.Add(score_sum[c] - ideal == dplus - dminus)
        absd = model.NewIntVar(0, n*max_score, f"absdev_{c}")
        model.Add(absd == dplus + dminus)
        absdevs.append(absd)

    model.Minimize(W_SPREAD*(u-l) + W_ABSDEV*sum(absdevs))

    # Solve
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 180.0
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return status, None, None, None, None

    assign = [-1]*n
    for i in range(n):
        for c in range(NUM_CLASSES):
            if solver.Value(x[i,c]) == 1:
                assign[i] = c; break

    sums = [solver.Value(ss) for ss in score_sum]
    leadcnt = [solver.Value(leaders_cnt[c]) for c in range(NUM_CLASSES)]
    has_transfer = [solver.Value(has_tr[c]) for c in range(NUM_CLASSES)]
    return status, assign, sums, ideal, (leadcnt, has_transfer)

# ========= RUN & SAVE =========
def main():
    df, bad_pairs, good_pairs = load_data()
    df = df.reset_index(drop=True)

    status, assign, sums, ideal, extra = solve(df, bad_pairs, good_pairs)
    print("Solver status:", status)
    if assign is None:
        print("No feasible solution with current settings.")
        return

    leadcnt, has_transfer = extra

    # assignments.csv
    rows = []
    for i, row in df.iterrows():
        rows.append({
            "student_id": row["id"],
            "name": row["name"],
            "class_id": assign[i],
            "score": int(row["score"]),
            "sex": row["sex"],
            "leader": int(row["lead"]),
            "piano": int(row["piano"]),
            "truant": int(row["truant"]),
            "sport_fast": int(row["sport"]),
            "prev_class": row["prev"],
            "club": row["club"],
            "transfer": int(row["transfer"]),
            "sibling_id": row["sib"],
        })
    pd.DataFrame(rows).to_csv(ASSIGN_OUT, index=False, encoding="utf-8-sig")

    # class_summary.csv
    by_class = defaultdict(list)
    for i, c in enumerate(assign):
        by_class[c].append(i)

    summary = []
    for c in range(NUM_CLASSES):
        idxs = by_class[c]
        size = len(idxs)
        ssum = sums[c]
        avg  = round(ssum/size, 2) if size else 0.0

        males = sum(1 for i in idxs if str(df.at[i,"sex"]).lower().startswith("m") or "남" in str(df.at[i,"sex"]))
        pcount= sum(int(df.at[i,"piano"]) for i in idxs)
        tcount= sum(int(df.at[i,"truant"]) for i in idxs)
        scount= sum(int(df.at[i,"sport"]) for i in idxs)
        leaders = leadcnt[c]
        trans_here = has_transfer[c]

        summary.append({
            "class_id": c,
            "size": size,
            "score_sum": ssum,
            "score_avg": avg,
            "male_count": males,
            "piano_count": pcount,
            "truant_count": tcount,
            "sportfast_count": scount,
            "leaders": leaders,
            "has_transfer": trans_here
        })
    pd.DataFrame(summary).to_csv(SUMMARY_OUT, index=False, encoding="utf-8-sig")

    # class_roster.csv (정렬된 명단)
    roster_rows = []
    for c in range(NUM_CLASSES):
        idxs = sorted([i for i, cc in enumerate(assign) if cc == c], key=lambda i: (str(df.at[i,"name"]), str(df.at[i,"id"])))
        for i in idxs:
            roster_rows.append({
                "class_id": c,
                "student_id": df.at[i, "id"],
                "name": df.at[i, "name"],
                "sex": df.at[i, "sex"],
                "score": int(df.at[i, "score"]),
                "leader": int(df.at[i, "lead"]),
                "piano": int(df.at[i, "piano"]),
                "truant": int(df.at[i, "truant"]),
                "sport_fast": int(df.at[i, "sport"]),
                "prev_class": df.at[i, "prev"],
                "club": df.at[i, "club"],
                "transfer": int(df.at[i, "transfer"]),
                "sibling_id": df.at[i, "sib"],
            })
    pd.DataFrame(roster_rows).to_csv(ROSTER_OUT, index=False, encoding="utf-8-sig")

    # Print absolute paths so you can click in terminal
    print(f"[OK] wrote:\n  {os.path.abspath(ASSIGN_OUT)}\n  {os.path.abspath(SUMMARY_OUT)}\n  {os.path.abspath(ROSTER_OUT)}")
    print("Score sums:", sums, "Spread:", max(sums)-min(sums), "Ideal:", ideal)
    print("Leaders per class:", leadcnt, " Transfer-class flags:", has_transfer)

if __name__ == "__main__":
    main()


