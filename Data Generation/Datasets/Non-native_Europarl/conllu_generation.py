from pathlib import Path
import os
import re
import pandas as pd
import stanza
from stanza.utils.conll import CoNLL

# ---------- CONFIG ----------
INPUT_XLSX = Path(r"EUPDCorp_english_DE_FR_IT_ES.xlsx").resolve()
OUTPUT_ROOT = Path(r"data").resolve()

# country value in the xlsx -> short code used for folder + file names
COUNTRY_CODES = {"Germany": "DE", "France": "FR", "Italy": "IT", "Spain": "ES"}
# folders created: DE_output_en_conllu, FR_output_en_conllu, IT_output_en_conllu, ES_output_en_conllu

LANGUAGE = "en"
USE_GPU = True
DOC_BATCH_SIZE = 128

# Rows starting with "(FR)", "(DE)", "(ES)", "(IT)" are EP interpretations of a speech
# given in another language, i.e. not English originals. Set False to keep them.
SKIP_INTERPRETED = True
# ----------------------------

LANG_TAG = re.compile(r"^\s*\(([A-Z]{2})\)\s*")


def clean_meta(value):
    return " ".join(str(value).split())


def write_conllu(doc, row, out_path):
    """Write one Stanza doc to CoNLL-U with speech metadata in the header."""
    if doc.sentences:
        first = doc.sentences[0]
        first.add_comment(f"# newdoc id = {row.doc_id}")
        first.add_comment(f"# speaker_id = {clean_meta(row.speaker_id)}")
        first.add_comment(f"# speaker_name = {clean_meta(row.speaker_name)}")
        first.add_comment(f"# speaker_country = {clean_meta(row.speaker_country)}")
    tmp_path = out_path.with_suffix(".conllu.tmp")
    CoNLL.write_doc2conll(doc, str(tmp_path))
    tmp_path.replace(out_path)  # only finished files get the .conllu name, so resuming is safe


def load_rows():
    df = pd.read_excel(INPUT_XLSX)

    required = {"speaker_id", "speaker_name", "speaker_country", "english_text"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns in {INPUT_XLSX.name}: {missing}")

    df = df[df["speaker_country"].isin(COUNTRY_CODES)].copy()
    df["english_text"] = df["english_text"].fillna("").astype(str).str.strip()
    df = df[df["english_text"] != ""]

    if SKIP_INTERPRETED:
        tag = df["english_text"].str.extract(LANG_TAG)[0]
        interpreted = tag.notna() & (tag != "EN")
        print(f"Skipping {interpreted.sum()} interpreted rows (text starts with a non-EN language tag)")
        df = df[~interpreted]

    df["code"] = df["speaker_country"].map(COUNTRY_CODES)
    df["doc_id"] = df["code"] + "_" + df["speaker_id"].astype(str)
    df["out_path"] = [
        OUTPUT_ROOT / f"{code}_output_en_conllu" / f"{doc_id}.conllu"
        for code, doc_id in zip(df["code"], df["doc_id"])
    ]

    if df["doc_id"].duplicated().any():
        raise SystemExit("speaker_id is not unique per row, so file names would collide. "
                         "Use a unique ID column instead.")

    print("Rows per country:")
    print(df["speaker_country"].value_counts().to_string())
    return df.reset_index(drop=True)


def main():
    import torch
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA devices:", torch.cuda.device_count())
    print("Device name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

    for code in COUNTRY_CODES.values():
        (OUTPUT_ROOT / f"{code}_output_en_conllu").mkdir(parents=True, exist_ok=True)

    df = load_rows()

    # Optional multi-GPU split: GPU_ID=0 NUM_GPUS=2 python xlsx_to_conllu.py  (and GPU_ID=1 in a 2nd shell)
    gpu_id = int(os.environ.get("GPU_ID", 0))
    num_gpus = int(os.environ.get("NUM_GPUS", 1))
    df = df.iloc[gpu_id::num_gpus]

    done_mask = df["out_path"].map(lambda p: p.exists())
    already_done = int(done_mask.sum())
    todo = df[~done_mask].reset_index(drop=True)
    total = len(df)
    print(f"GPU {gpu_id}/{num_gpus}: {total} rows, {already_done} already done, {len(todo)} to process")
    if todo.empty:
        return

    print(f"Loading Stanza pipeline (GPU={USE_GPU})...")
    nlp = stanza.Pipeline(
        lang=LANGUAGE,
        processors="tokenize,mwt,pos,lemma,depparse",
        use_gpu=USE_GPU,
        tokenize_batch_size=2000,
    )

    processed_count = already_done
    failed_count = 0

    for batch_start in range(0, len(todo), DOC_BATCH_SIZE):
        batch = todo.iloc[batch_start:batch_start + DOC_BATCH_SIZE]
        print(f"\nBatch {batch_start // DOC_BATCH_SIZE + 1} "
              f"(rows {batch_start + 1}–{batch_start + len(batch)} of {len(todo)})")

        try:
            in_docs = [stanza.Document([], text=t) for t in batch["english_text"]]
            out_docs = nlp(in_docs)
            if not isinstance(out_docs, list):
                out_docs = [out_docs]
        except Exception as e:
            # One bad text should not cost the whole batch: retry row by row.
            print(f"Batch error ({e}); retrying rows one by one")
            out_docs = []
            for row in batch.itertuples():
                try:
                    out_docs.append(nlp(row.english_text))
                except Exception as e2:
                    print(f"NLP error {row.doc_id}: {e2}")
                    out_docs.append(None)

        for row, doc in zip(batch.itertuples(), out_docs):
            if doc is None:
                failed_count += 1
                continue
            try:
                write_conllu(doc, row, row.out_path)
                processed_count += 1
            except Exception as e:
                print(f"Error writing {row.doc_id}: {e}")
                failed_count += 1

        print(f"Processed: {processed_count}/{total} (failed so far: {failed_count})")

    print("\nAll batches completed.")
    print(f"Total successful: {processed_count}, failed: {failed_count}")


if __name__ == "__main__":
    main()
