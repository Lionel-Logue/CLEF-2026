from google.colab import drive
drive.mount('/content/drive')

import os
import zipfile

# Define the directory and zip file path
data_dir = 'data'
path_to_zip_file = '/content/drive/MyDrive/CLEF-2026/test_dataset.zip'

# Create the directory if it doesn't exist
if not os.path.exists(data_dir):
    os.makedirs(data_dir)
    print(f"Directory '{data_dir}' created.")

# Check if directory is empty before extracting
if not os.listdir(data_dir):
    print(f"Extracting {path_to_zip_file}...")
    try:
        with zipfile.ZipFile(path_to_zip_file, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print(f"Successfully extracted to {data_dir}")
    except FileNotFoundError:
        print(f"Error: The file {path_to_zip_file} was not found.")
else:
    print(f"Directory '{data_dir}' is not empty. Skipping extraction.")

!pip install vllm transformers sentence-transformers nltk tqdm python-dotenv

import os
import json
import gc
import torch
import shutil
import nltk
import re
from tqdm import tqdm
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datetime import datetime
from vllm import LLM, SamplingParams

# Ensure NLTK punkt is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

BASE_DATA_PATH = 'data'
TEST_DATA_PATH = os.path.join(BASE_DATA_PATH, 'test_dataset')

# --- ENVIRONMENT CONFIGURATION ---
ENVIRONMENT = "large"

# NLI model config per environment
NLI_CONFIG = {
    "large": {
        "model_name": "roberta-large-mnli",
        "use_fp16": True,
        "batch_size": 512,  # uses 13 gb vram
    },
    "medium": {
        "model_name": "cross-encoder/nli-distilroberta-base",
        "use_fp16": False,  # distilroberta is small enough without FP16
        "batch_size": 64,
    }
}

NLI_MODEL_NAME = NLI_CONFIG[ENVIRONMENT]["model_name"]
NLI_USE_FP16 = NLI_CONFIG[ENVIRONMENT]["use_fp16"]
NLI_BATCH_SIZE = NLI_CONFIG[ENVIRONMENT]["batch_size"]

# Global variables for models to allow load/unload
_nli_tokenizer = None
_nli_model = None
_llm_model = None

def load_nli(nli_env="large"):
    global _nli_tokenizer, _nli_model
    if _nli_model is None:
        config = NLI_CONFIG[nli_env]
        print(f"Loading NLI model: {config['model_name']} (FP16={config['use_fp16']}, batch_size={config['batch_size']})")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _nli_tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
        _nli_model = AutoModelForSequenceClassification.from_pretrained(config['model_name'])
        if config['use_fp16'] and device == "cuda":
            _nli_model = _nli_model.half()  # FP16 halves VRAM and speeds up inference
        _nli_model = _nli_model.to(device)
        _nli_model.eval()

def unload_nli():
    global _nli_tokenizer, _nli_model
    if _nli_model is not None:
        print("Unloading NLI model to free VRAM...")
        del _nli_model
        del _nli_tokenizer
        _nli_model = None
        _nli_tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

_vllm_model = None
_vllm_tokenizer = None

def load_vllm():
    global _vllm_model, _vllm_tokenizer
    if _vllm_model is None:
        print("Loading vLLM engine...")
        model_name = "Qwen/Qwen3-8B-AWQ"

        # Load the tokenizer separately to apply proper Chat Templates
        _vllm_tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Load the model with vLLM.
        # max_model_len limits context to save VRAM on the T4
        _vllm_model = LLM(
            model=model_name,
            quantization="awq",
            max_model_len=32768,
            gpu_memory_utilization=0.9, # Dedicate 90% of VRAM to vLLM
            enforce_eager=True
        )

def unload_vllm():
    global _vllm_model, _vllm_tokenizer
    if _vllm_model is not None:
        print("Unloading vLLM...")
        del _vllm_model
        del _vllm_tokenizer
        _vllm_model = None
        _vllm_tokenizer = None
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def chunk_document(document, chunk_size=3, chunk_overlap=1):
    # Basic text cleaning
    processed_doc = " ".join(document.split())
    sentences = nltk.sent_tokenize(processed_doc)

    chunks = []
    if len(sentences) <= chunk_size:
        return [processed_doc]

    for i in range(0, len(sentences), chunk_size - chunk_overlap):
        chunk = " ".join(sentences[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

def process_evidence(document, claim, top_k=5, nli_env="large"):
    load_nli(nli_env)

    chunks = chunk_document(document)
    if not chunks:
        return ""

    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = NLI_CONFIG[nli_env]["batch_size"]

    # --- BATCHED NLI INFERENCE ---
    all_scores = []
    with torch.no_grad():
        for batch_start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[batch_start:batch_start + batch_size]

            inputs = _nli_tokenizer(
                batch_chunks,
                [claim] * len(batch_chunks),
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(device)

            outputs = _nli_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)

            contradiction_probs = probs[:, 0].cpu().tolist()
            entailment_probs = probs[:, 2].cpu().tolist()

            for i, chunk in enumerate(batch_chunks):
                relevance_score = max(contradiction_probs[i], entailment_probs[i])
                all_scores.append((relevance_score, chunk))

    all_scores.sort(key=lambda x: x[0], reverse=True)
    top_chunks = [chunk for score, chunk in all_scores[:top_k]]

    return " ".join(top_chunks)

def cache_nli_evidence(dataset_path, start_idx=0, end_idx=None, cache_filename="nli_cache.json"):
    dataset = json.load(open(os.path.join(dataset_path, 'test.json'), 'r'))

    # If end_idx is not specified, process until the end of the dataset
    if end_idx is None:
        end_idx = len(dataset)

    # Slice the dataset for the specified range
    dataset = dataset[start_idx:end_idx]
    print(f"Caching claims from index {start_idx} to {end_idx - 1} (total: {len(dataset)})...")

    print("--- PASS 1: Evidence Extraction (NLI) ---")
    load_nli("large")
    processed_items = []

    for item in tqdm(dataset, desc='Filtering evidence'):
        _id = item['metadata']['id']
        claim = item['metadata']['claim']
        claimant = item['metadata']['claimant']
        original_veracity = item['label']['original_rating']
        evidence_docs = item['metadata']['premise_articles']

        evidence_content = {}
        for source, filename in evidence_docs.items():
            file_path = os.path.join(TEST_DATA_PATH, 'evidence_docs', filename)
            if os.path.exists(file_path):
                if filename.endswith('.txt'):
                    with open(file_path, 'r') as f:
                        content = f.read()
                elif filename.endswith('.json'):
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                        content = " ".join(data)

                if content:
                    filtered = process_evidence(content, claim, top_k=5, nli_env="large")
                    if filtered.strip():
                        evidence_content[source] = filtered

        processed_items.append({
            "id": _id, "claim": claim, "claimant": claimant,
            "veracity": original_veracity, "evidence": evidence_content
        })

    unload_nli()

    # Save the filtered evidence to a cache file
    cache_path = os.path.join(dataset_path, cache_filename)

    json.dump(processed_items, open(cache_path, 'w'), indent=4)
    print(f"\nNLI Evidence successfully cached to: {cache_path}")

    # Copy to Google Drive folder
    drive_folder = '/content/drive/MyDrive/CLEF-2026/Outputs/Cache'
    if os.path.exists(drive_folder):
        drive_cache_path = os.path.join(drive_folder, cache_filename)
        shutil.copy2(cache_path, drive_cache_path)
        print(f"File successfully copied to Google Drive: {drive_cache_path}")
    else:
        print(f"Warning: Could not find Drive folder at {drive_folder}. Skipping copy.")

def run_vllm_from_cache(dataset_path, cache_filename="nli_cache.json", start_idx=0, end_idx=None):
    cache_path = os.path.join(dataset_path, cache_filename)

    if not os.path.exists(cache_path):
        print(f"Cache file not found at {cache_path}! Run cache_nli_evidence() first.")
        return

    print(f"Loading cached NLI evidence from {cache_filename}...")
    processed_items = json.load(open(cache_path, 'r'))

    # If end_idx is not specified, process until the end of the cached dataset
    if end_idx is None:
        end_idx = len(processed_items)

    # Slice the cached items
    processed_items = processed_items[start_idx:end_idx]
    print(f"Running claims from index {start_idx} to {end_idx - 1} (total: {len(processed_items)})...")

    print("--- PASS 2: Batch Article Generation (vLLM) ---")
    load_vllm()

    prompts = []

    # 1. Build and truncate all prompts
    for p in processed_items:
        formatted_evidence = ""
        for url, content in p["evidence"].items():
            if content.strip():
                formatted_evidence += f"\n[Source URL: {url}]\n{content}\n"

        # 16,000 character truncation to prevent VLLMValidationError
        if len(formatted_evidence) > 16000:
            formatted_evidence = formatted_evidence[:16000] + "\n...[EVIDENCE TRUNCATED DUE TO LENGTH]..."

        claimant = p["claimant"][0] if isinstance(p["claimant"], list) and p["claimant"] else p["claimant"]

        # The System Prompt
        system_msg = """You are an expert, meticulous fact-checker. Your task is to write a highly precise fact-checking article justifying the verdict for a given claim.
        Follow the exact reasoning and output format shown in the example below.

        INSTRUCTIONS:
        1. Write a full fact-checking article that includes a Headline, a detailed Analysis section explaining how the evidence leads to the verdict, and a brief Conclusion.
        2. You MUST cite your sources. When you state a fact from the evidence, append the citation exactly at the end of the sentence in this format: (source: <url>).
        3. DO NOT group citations (e.g., avoid (source: <url1>; <url2>)). Write one fact per sentence, and cite the single source that provided that fact.
        4. DO NOT invent or hallucinate sources or information. Only use the provided evidence.

        begin EXAMPLE:
          Claim: "A California family was ticketed after holding a Viking funeral at a local lake."
          Claimant: None
          Verdict: false

          Evidence:
          [Source URL: http://www.snopes.com/tag/nc-scooper]
          NC Scooper is listed among Snopes' tagged sources. Articles from NC Scooper include the Viking funeral story from June 2017, alongside other satirical pieces such as claims about the Georgia Guidestones being stolen and Donald Trump's health deteriorating.

          [Source URL: http://www.snopes.com/2016/01/14/fake-news-sites/]
          Snopes' Field Guide to Fake News Sites identifies NC Scooper (Nevada County Scooper) as one of the few ostensibly humor-based fake news sites whose items floated around social media. Most articles published by NC Scooper were clearly satirical in nature and not intended to deceive readers. Among NC Scooper's crossover bits were pieces claiming official "gun confiscation units" were taking people's weapons and that Sen. Bernie Sanders called for "chemtrail reform."

          ---
          THOUGHT PROCESS:
          1. The claim states a California family was ticketed for holding a Viking funeral at a local lake.
          2. The Snopes tag page (snopes.com/tag/nc-scooper) lists this Viking funeral story as originating from NC Scooper, a known satirical website.
          3. Snopes' Field Guide to Fake News Sites (snopes.com/2016/01/14/fake-news-sites/) explicitly classifies NC Scooper as a humor-based fake news site whose stories are satirical in nature.
          4. Since the story originates entirely from a satirical source with no corroborating real news coverage, the verdict "false" is well-supported.
          ---
          ARTICLE:
          ## Fact Check: Was a Family Cited for a Viking Funeral on a California Lake?

          **Verdict: False**

          The claim that a California family was ticketed after holding a Viking funeral at a local lake is false. The story originated from the Nevada County Scooper (NC Scooper), a website that Snopes has tagged as a recurring source of fabricated content (source: http://www.snopes.com/tag/nc-scooper). Snopes' comprehensive Field Guide to Fake News Sites explicitly identifies NC Scooper as "one of the few ostensibly humor-based fake news sites whose items floated around social media," noting that most of its articles "were clearly satirical in nature and not intended to deceive readers" (source: http://www.snopes.com/2016/01/14/fake-news-sites/). The site itself describes its content as satire in its own manifesto. No legitimate news sources reported on any such incident actually occurring.

          In conclusion, this claim is false. The story was a satirical fabrication published by NC Scooper, a well-documented fake news and humor site.
        end EXAMPLE

        Now, apply the same reasoning process to the following real claim:"""

        user_msg = f"Claim: {p['claim']}\nClaimant: {claimant}\nVerdict: {p['veracity']}\nEvidence:\n{formatted_evidence}\n\nProvide your THOUGHT PROCESS and then the ARTICLE, exactly as shown in the example."

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ]

        final_prompt = _vllm_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(final_prompt)

    # 2. Strict generation rules
    sampling_params = SamplingParams(
        temperature=0.2,
        max_tokens=8192,
        stop_token_ids=[_vllm_tokenizer.eos_token_id]
    )

    print(f"Feeding {len(prompts)} prompts to vLLM in parallel...")
    outputs = _vllm_model.generate(prompts, sampling_params)

    # 3. Extract results and identify model name BEFORE unloading
    model_name_safe = _vllm_model.llm_engine.model_config.model.split('/')[-1]

    results = []
    for i, output in enumerate(outputs):
        full_text = output.outputs[0].text
        cleaned_text = re.sub(r'<think>.*?</think>', '', full_text, flags=re.DOTALL)
        if "ARTICLE:" in cleaned_text:
            cleaned_text = cleaned_text.split("ARTICLE:")[-1]
        article_text = cleaned_text.strip()
        results.append({
            "id": processed_items[i]["id"],
            "factchecking_article": article_text
        })

    unload_vllm()

    # 4. Save Final Output (Updated filename to include range)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"prediction_{model_name_safe}_range_{start_idx}_to_{end_idx}_{timestamp}.json"

    output_path = os.path.join(dataset_path, filename)
    json.dump(results, open(output_path, 'w'), indent=4)
    print(f"\nFinal predictions successfully saved to: {output_path}")

    # 5. Copy to Google Drive folder
    drive_folder = '/content/drive/MyDrive/CLEF-2026/Outputs'
    if os.path.exists(drive_folder):
        drive_output_path = os.path.join(drive_folder, filename)
        shutil.copy2(output_path, drive_output_path)
        print(f"File successfully copied to Google Drive: {drive_output_path}")
    else:
        print(f"Warning: Could not find Drive folder at {drive_folder}. Skipping copy.")
