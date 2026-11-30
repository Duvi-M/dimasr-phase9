"""Validate a complete DimASR prediction ZIP against label-free input files."""
import argparse
import json
import re
import zipfile
from pathlib import Path

DATASETS=("eng_restaurant","eng_laptop","jpn_hotel","jpn_finance","rus_restaurant",
          "tat_restaurant","ukr_restaurant","zho_restaurant","zho_laptop","zho_finance")

def validate(archive,input_dir):
    with zipfile.ZipFile(archive) as bundle:
        members=[name for name in bundle.namelist() if not name.endswith("/")]
        expected={f"pred_{dataset}.jsonl" for dataset in DATASETS}
        names=[Path(name).name for name in members]
        if set(names)!=expected or len(names)!=len(expected):
            raise ValueError("ZIP must contain exactly one prediction file for every dataset")
        total=0
        for member in members:
            dataset=Path(member).name.removeprefix("pred_").removesuffix(".jsonl")
            inputs=list(map(json.loads,(input_dir/f"{dataset}.jsonl").read_text().splitlines()))
            gold_ids=[r["ID"] for r in inputs]
            if len(gold_ids)!=len(set(gold_ids)):raise ValueError("Duplicate input IDs")
            records=list(map(json.loads,bundle.read(member).decode().splitlines()))
            ids=[r["ID"] for r in records]
            if len(ids)!=len(set(ids)) or set(ids)!=set(gold_ids):
                raise ValueError(f"{dataset}: missing, extra, or duplicate IDs")
            lookup={r["ID"]:r for r in records}
            for row in inputs:
                predicted=lookup[row["ID"]]["Aspect_VA"]
                if [q["Aspect"] for q in predicted]!=row["Aspect"]:
                    raise ValueError(f"{dataset}: aspect strings/order differ")
                for item in predicted:
                    value=item["VA"]
                    if not isinstance(value,str) or not re.fullmatch(r"[1-9]\.\d{2}#[1-9]\.\d{2}",value):
                        raise ValueError("VA must be a two-decimal V#A string")
                    if any(not 1<=float(x)<=9 for x in value.split("#")):raise ValueError("VA outside [1,9]")
                    total+=1
    return {"datasets":len(DATASETS),"aspects":total,"status":"valid_local_schema"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path);p.add_argument("input_dir",type=Path)
    a=p.parse_args();print(json.dumps(validate(a.archive,a.input_dir),indent=2))
if __name__=="__main__":main()
