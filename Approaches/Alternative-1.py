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
        "batch_size": 512,
    },
    "medium": {
        "model_name": "cross-encoder/nli-distilroberta-base",
        "use_fp16": False,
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
            _nli_model = _nli_model.half()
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
        model_name = "cyankiwi/Qwen3.5-9B-AWQ-4bit"

        # Load the tokenizer separately to apply proper Chat Templates
        _vllm_tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Load the model with vLLM.
        _vllm_model = LLM(
            model=model_name,
            max_model_len=32768,
            gpu_memory_utilization=0.9, # Dedicate 90% of VRAM to vLLM
            enforce_eager=True,
            language_model_only=True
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
                # Store original index to restore order later
                chunk_idx = batch_start + i
                all_scores.append((relevance_score, chunk_idx, chunk))

    # Sort by relevance score descending to pick the top_k
    all_scores.sort(key=lambda x: x[0], reverse=True)
    top_items = all_scores[:top_k]

    # Re-sort by original document order
    top_items.sort(key=lambda x: x[1])
    top_chunks = [item[2] for item in top_items]

    return " ".join(top_chunks)

def cache_nli_evidence(dataset_path, start_idx=0, end_idx=None, cache_filename="nli_cache.json", source_filename='test.json'):
    dataset = json.load(open(os.path.join(dataset_path, source_filename), 'r'))

    # If end_idx is not specified, process until the end of the dataset
    if end_idx is None:
        end_idx = len(dataset)

    # Slice the dataset for the specified range
    dataset = dataset[start_idx:end_idx]
    print(f"Caching claims from index {start_idx} to {end_idx - 1} (total: {len(dataset)})...")

    print("--- PASS 1: Evidence Extraction (NLI) ---")
    load_nli("large")
    processed_items = []

    # Dynamic save paths
    cache_path = os.path.join(dataset_path, cache_filename)
    drive_folder = '/content/drive/MyDrive/CLEF-2026/Outputs/Cache'

    for item in tqdm(dataset, desc='Filtering evidence'):
        _id = item['metadata']['id']
        claim = item['metadata']['claim']
        claimant = item['metadata']['claimant']
        original_veracity = item['label']['original_rating']
        evidence_docs = item['metadata']['premise_articles']

        evidence_content = {}
        for source, filename in evidence_docs.items():
            # Try both subdirectory layouts: test set uses 'evidence_docs/', valid set uses 'articles/'
            file_path = None
            for subdir in ['evidence_docs', 'articles']:
                candidate = os.path.join(dataset_path, subdir, filename)
                if os.path.exists(candidate):
                    file_path = candidate
                    break
            if file_path is None:
                continue
            content = None  # reset each iteration — prevents leaking from previous loop
            if filename.endswith('.txt'):
                with open(file_path, 'r', errors='replace') as f:
                    content = f.read()
            elif filename.endswith('.json'):
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    content = " ".join(data)
            else:
                continue  # skip unsupported file types cleanly

            # Skip HTML stubs / social share pages / empty scraped files.
            # Real evidence articles are at least a few hundred characters.
            if content and len(content.strip()) >= 200:
                # Apply NLI chunk filtering to ALL documents to eliminate noisy paragraphs
                filtered = process_evidence(content, claim, top_k=5, nli_env="large")

                if filtered and filtered.strip():
                    evidence_content[source] = filtered.strip()
            # Track all docs (even short or completely empty ones) for fallback
            else:
                if '_fallback_docs' not in locals():
                    _fallback_docs = {}
                # If it's completely empty, add a dummy text so the LLM doesn't crash from missing URLs
                _fallback_docs[source] = content.strip() if (content and content.strip()) else "(Content could not be retrieved by the scraper)"

        # Guarantee at least one evidence document per claim.
        # If all docs were filtered out (< 200 chars), include the longest one.
        if not evidence_content:
            fallback = locals().get('_fallback_docs', {})
            if fallback:
                best_source = max(fallback, key=lambda s: len(fallback[s]))
                evidence_content[best_source] = fallback[best_source]
                print(f"  ID {_id}: All docs <200 chars or empty, using fallback ({len(fallback[best_source])} chars)")
            else:
                # Absolute last resort if there were no premise articles in the metadata at all
                print(f"  ID {_id}: No premise articles existed for this claim.")
        _fallback_docs = {}  # reset for next item

        processed_items.append({
            "id": _id, "claim": claim, "claimant": claimant,
            "veracity": original_veracity, "evidence": evidence_content
        })

        # --- Dynamic Save ---
        json.dump(processed_items, open(cache_path, 'w'), indent=4)
        if os.path.exists(drive_folder):
            drive_cache_path = os.path.join(drive_folder, cache_filename)
            shutil.copy2(cache_path, drive_cache_path)

    unload_nli()

    print(f"\nNLI Evidence successfully cached to: {cache_path}")

def fix_citations(article_text, evidence_dict):
    if not evidence_dict:
        return article_text

    valid_urls = set(evidence_dict.keys())

    def _word_set(text):
        """Extract a lowercased word set for fast overlap scoring."""
        return set(re.findall(r'[a-z0-9]{3,}', text.lower()))

    # Pre-compute word sets for each evidence URL
    evidence_word_sets = {}
    for url, content in evidence_dict.items():
        evidence_word_sets[url] = _word_set(content)

    def _best_url_for_sentence(sentence):
        """Find the evidence URL whose content best matches the sentence."""
        sent_words = _word_set(sentence)
        if not sent_words:
            # Fall back to first available URL
            return next(iter(valid_urls))
        best_url = None
        best_score = -1
        for url, ew in evidence_word_sets.items():
            overlap = len(sent_words & ew)
            if overlap > best_score:
                best_score = overlap
                best_url = url
        return best_url

    # Split text into sentences (by period/excl/question followed by space)
    # and process each sentence's citations
    pattern = re.compile(r'\(source:\s*([^)]+)\)', re.IGNORECASE)

    def _replace_citation(match):
        raw_urls_str = match.group(1)
        # Handle semicolon/comma-separated URLs in one tag
        raw_urls = [u.strip() for u in re.split(r';|,', raw_urls_str) if u.strip()]
        fixed_urls = []
        for u in raw_urls:
            u_clean = re.sub(r'^source:\s*', '', u, flags=re.IGNORECASE).strip()
            u_clean = re.sub(r'^<|>$', '', u_clean)
            if u_clean in valid_urls:
                fixed_urls.append(u_clean)
            else:
                # Find the sentence containing this citation for context matching
                # Use the full article text around the match position
                start = max(0, match.start() - 500)
                context = article_text[start:match.start()]
                # Get the last sentence-like chunk
                last_sent = context.split('.')[-1] if '.' in context else context
                best = _best_url_for_sentence(last_sent)
                if best:
                    fixed_urls.append(best)
        if not fixed_urls:
            return match.group(0)  # keep original if nothing matched
        # Deduplicate while preserving order
        seen = set()
        unique = []
        for u in fixed_urls:
            if u not in seen:
                seen.add(u)
                unique.append(u)
        if len(unique) == 1:
            return f'(source: {unique[0]})'
        return '; '.join(f'(source: {u})' for u in unique)

    fixed_article = pattern.sub(_replace_citation, article_text)
    return fixed_article

def run_vllm_from_cache_COT(dataset_path, cache_filename="nli_cache.json", start_idx=0, end_idx=None):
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

    model_name_safe = _vllm_model.llm_engine.model_config.model.split('/')[-1]

    # Setup Dynamic Save Paths
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"prediction_{model_name_safe}_range_{start_idx}_to_{end_idx}_{timestamp}.json"
    output_path = os.path.join(dataset_path, filename)
    drive_folder = '/content/drive/MyDrive/CLEF-2026/Outputs'

    final_results = []
    chunk_size = 50

    for chunk_start in range(0, len(processed_items), chunk_size):
        chunk_items = processed_items[chunk_start:chunk_start + chunk_size]
        prompts = []

        # 1. Build and truncate all prompts
        for p in chunk_items:
            formatted_evidence = ""
            # Collect the exact valid URLs from the evidence dict
            valid_urls = [url for url, content in p["evidence"].items() if content.strip()]
            for url in valid_urls:
                content = p["evidence"][url]
                formatted_evidence += f"\n[Source URL: {url}]\n{content}\n"

            # 16,000 character truncation to prevent VLLMValidationError
            if len(formatted_evidence) > 16000:
                formatted_evidence = formatted_evidence[:16000] + "\n...[EVIDENCE TRUNCATED DUE TO LENGTH]..."

            # Build a bulleted list of ONLY the valid URLs to inject into the prompt
            valid_urls_list = "\n".join(f"  - {u}" for u in valid_urls) if valid_urls else "  (no evidence provided)"

            claimant = p["claimant"][0] if isinstance(p["claimant"], list) and p["claimant"] else p["claimant"]

            # The System Prompt
            system_msg = """You are an expert, meticulous fact-checker. Your task is to write a comprehensive, detailed fact-checking article justifying the verdict for a given claim.
            Follow the exact reasoning and output format shown in the example below.
            Write a thorough article that discusses EACH piece of evidence individually. The article should be at least 2000 characters long.

            CITATION RULES (STRICT — violating these will invalidate your article):
            1. You MUST cite your sources inline. When you state a fact from the evidence, append the citation at the end of the sentence in this format: (source: <url>).
            2. You MUST ONLY use URLs that appear in the "PERMITTED CITATION URLS" list provided in the user message. Do NOT cite any URL that is not in that list. Do NOT invent, paraphrase, or shorten any URL.
            3. Copy each URL character-for-character exactly as it appears in the [Source URL: ...] tag and in the permitted list.
            4. You may cite multiple URLs per sentence using semicolons: (source: <url1>; <url2>).
            5. Do NOT invent or hallucinate information. Only use facts present in the provided evidence blocks.
            6. You should cite as many URLs as necessary to support your claims, but do not force citations for sources that contain only irrelevant noise or sharing links.

            begin EXAMPLE:
              Claim: "A California family was ticketed after holding a Viking funeral at a local lake."
              Claimant: None
              Verdict: false

              PERMITTED CITATION URLS:
                - http://www.snopes.com/tag/nc-scooper
                - http://www.snopes.com/2016/01/14/fake-news-sites/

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

            user_msg = (
                f"Claim: {p['claim']}\n"
                f"Claimant: {claimant}\n"
                f"Verdict: {p['veracity']}\n\n"
                f"PERMITTED CITATION URLS (you may ONLY cite these exact URLs, copied character-for-character):\n"
                f"{valid_urls_list}\n\n"
                f"Evidence:\n{formatted_evidence}\n\n"
                f"Provide your THOUGHT PROCESS and then the ARTICLE, exactly as shown in the example. "
                f"Every factual sentence MUST end with (source: <one of the permitted URLs above>). "
                f"Do NOT cite any URL not in the permitted list above. "
                f"Use the permitted URLs to support your analysis. You do not need to cite every single URL if some provide only irrelevant noise, but cite as many as necessary to build a comprehensive factual argument. "
                f"Write a comprehensive article of at least 2000 characters."
            )

            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ]

            final_prompt = _vllm_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True #change to disable thinking
                )
            prompts.append(final_prompt)

        # 2. Strict generation rules with Repetition Penalty to prevent loops
        sampling_params = SamplingParams(
            temperature=0.2,
            max_tokens=16384,
            repetition_penalty=1.1, # <--- This tells the model to stop repeating itself
            stop_token_ids=[_vllm_tokenizer.eos_token_id]
        )

        print(f"Feeding {len(prompts)} prompts to vLLM (Chunk {chunk_start//chunk_size + 1})...")

        # 3. Auto-Retry Logic Variables
        max_retries = 2

        # Lists to keep track of what needs to be run (or re-run)
        active_prompts = prompts
        active_items = chunk_items

        for attempt in range(max_retries + 1):
            if not active_prompts:
                break # All prompts succeeded!

            if attempt > 0:
                print(f"--- RETRY ATTEMPT {attempt}: Re-running {len(active_prompts)} stuck outliers ---")

            outputs = _vllm_model.generate(active_prompts, sampling_params)

            failed_prompts_this_round = []
            failed_items_this_round = []

            for i, output in enumerate(outputs):
                full_text = output.outputs[0].text

                item_id = active_items[i]['id']

                cleaned_text = re.sub(r'<think>.*?</think>', '', full_text, flags=re.DOTALL)
                # Handle unclosed <think> — strip from <think> to end
                cleaned_text = re.sub(r'<think>.*', '', cleaned_text, flags=re.DOTALL)
                # Strip orphan </think> tags (model sometimes emits closing tag without opening)
                cleaned_text = cleaned_text.replace('</think>', '')

                cleaned_text = re.sub(
                    r'(\*\*Wait.*?\*\*\s*\n?){3,}',
                    '', cleaned_text, flags=re.DOTALL
                )
                # Single character repeated 50+ times (e.g. "00000...")
                cleaned_text = re.sub(r'(.)\1{49,}', '', cleaned_text)
                # Short pattern repeated 10+ times
                cleaned_text = re.sub(r'(.{2,10}?)\1{9,}', '', cleaned_text)

                # If THOUGHT PROCESS appears before the first ## heading, strip it
                thought_pos = cleaned_text.find('THOUGHT PROCESS')
                heading_pos = cleaned_text.find('## ')
                if thought_pos != -1 and heading_pos != -1 and thought_pos < heading_pos:
                    cleaned_text = cleaned_text[heading_pos:]
                elif thought_pos != -1 and heading_pos == -1:
                    # THOUGHT PROCESS exists but no article heading — try ARTICLE: marker
                    pass  # fall through to marker check below

                # Try case-insensitive ARTICLE: markers
                split_done = False
                for marker in ['ARTICLE:', 'Article:', '**ARTICLE:**', '**Article:**',
                              'ARTICLE :', '---\nARTICLE', '---\nArticle']:
                    if marker in cleaned_text:
                        cleaned_text = cleaned_text.split(marker)[-1]
                        split_done = True
                        break

                if not split_done:
                    # Fallback: find first ## heading and strip preamble
                    m = re.search(r'##\s', cleaned_text)
                    if m and m.start() > 200:
                        # There's substantial preamble before the article heading
                        cleaned_text = cleaned_text[m.start():]

                # If the model wrote the article, then self-reviewed, then rewrote it,
                # keep only the LAST complete article (starts with ## Fact Check or ## heading)
                heading_matches = [m.start() for m in re.finditer(r'## Fact Check', cleaned_text)]
                if len(heading_matches) > 1:
                    # Keep from the last ## Fact Check heading
                    cleaned_text = cleaned_text[heading_matches[-1]:]

                # Strip trailing model self-review content (indented lines, "Double Check", etc.)
                cleaned_text = re.sub(
                    r'\n\s{4,}(?:Double Check|Wait|Revised|Final|Self-Correction|Checking|Ready).*',
                    '', cleaned_text, flags=re.DOTALL
                )

                cleaned_text = re.sub(r'\s*\(source:\s*none\s*\)', '', cleaned_text, flags=re.IGNORECASE)

                cleaned_text = cleaned_text.strip()

                has_article = '## ' in cleaned_text or 'Verdict' in cleaned_text
                if not has_article or len(cleaned_text) < 200:
                    print(f"Degenerate output for ID {item_id} ({len(cleaned_text)} chars, has_article={has_article}). Queuing for retry.")
                    failed_prompts_this_round.append(active_prompts[i])
                    failed_items_this_round.append(active_items[i])
                    continue

                item_evidence = active_items[i].get("evidence", {})
                cleaned_text = fix_citations(cleaned_text, item_evidence)

                final_results.append({
                    "id": item_id,
                    "factchecking_article": cleaned_text
                })

            # Set up the next loop with only the failed prompts
            active_prompts = failed_prompts_this_round
            active_items = failed_items_this_round

        # 4. Handle any that STILL failed after max_retries
        for item in active_items:
            print(f"Giving up on ID {item['id']} after {max_retries} retries.")
            final_results.append({
                "id": item["id"],
                "factchecking_article": "Generation failed or got stuck in a thinking loop."
            })

        # --- Dynamic Save ---
        json.dump(final_results, open(output_path, 'w'), indent=4)
        if os.path.exists(drive_folder):
            drive_output_path = os.path.join(drive_folder, filename)
            shutil.copy2(output_path, drive_output_path)

    unload_vllm()
    print(f"\nFinal predictions successfully saved to: {output_path}")
