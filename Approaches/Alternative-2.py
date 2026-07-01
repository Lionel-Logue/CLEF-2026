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

!pip install sentence_transformers ffmpeg

!pip install torchcodec --index-url=https://download.pytorch.org/whl/cpu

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

# Safely import sentence_transformers to avoid torchcodec RuntimeError
try:
    from sentence_transformers import SentenceTransformer, util
except RuntimeError as e:
    print(f"Caught expected torchcodec error: {e}")
    print("Applying workaround for sentence-transformers import...")
    import sys
    # Manually mask torchcodec if it's causing a crash
    sys.modules['torchcodec'] = None
    from sentence_transformers import SentenceTransformer, util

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

_bi_encoder_model = None

def load_bi_encoder():
    global _bi_encoder_model
    if _bi_encoder_model is None:
        print("Loading Bi-Encoder model: all-mpnet-base-v2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _bi_encoder_model = SentenceTransformer('all-mpnet-base-v2', device=device)

def unload_bi_encoder():
    global _bi_encoder_model
    if _bi_encoder_model is not None:
        print("Unloading Bi-Encoder model to free VRAM...")
        del _bi_encoder_model
        _bi_encoder_model = None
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

def retrieve_top_k_chunks(document, claim, top_k=30, chunk_size=4, chunk_overlap=1):
    load_bi_encoder()
    chunks = chunk_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        return []

    # Encode claim and chunks
    claim_embedding = _bi_encoder_model.encode(claim, convert_to_tensor=True)
    chunk_embeddings = _bi_encoder_model.encode(chunks, convert_to_tensor=True)

    # Compute cosine similarities
    cos_scores = util.cos_sim(claim_embedding, chunk_embeddings)[0]

    # Sort and get top_k
    top_results = torch.topk(cos_scores, k=min(top_k, len(chunks)))

    # Return the chunks corresponding to top scores
    top_chunks_indices = top_results[1].tolist()
    return [(idx, chunks[idx]) for idx in top_chunks_indices]

def rerank_with_nli(retrieved_chunks, claim, top_k=8, nli_env="large", min_relevance=0.3):
    if not retrieved_chunks:
        return ""

    load_nli(nli_env)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = NLI_CONFIG[nli_env]["batch_size"]

    chunks = [chunk_text for _, chunk_text in retrieved_chunks]
    original_indices = [idx for idx, _ in retrieved_chunks]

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
            neutral_probs = probs[:, 1].cpu().tolist()
            entailment_probs = probs[:, 2].cpu().tolist()

            for i, chunk in enumerate(batch_chunks):
              primary_score = max(contradiction_probs[i], entailment_probs[i])
              boosted_score = primary_score + (neutral_probs[i] * 0.2)
              chunk_idx = batch_start + i
              orig_idx = original_indices[chunk_idx]
              all_scores.append((boosted_score, orig_idx, chunk))
    all_scores = [(score, idx, chunk) for score, idx, chunk in all_scores if score >= min_relevance]

    if not all_scores:
      all_scores = sorted(all_scores, key=lambda x: x[0], reverse=True)[:3]
    all_scores.sort(key=lambda x: x[0], reverse=True)

    high_score_count = sum(1 for score, _, _ in all_scores if score > 0.7)
    adaptive_k = min(top_k + high_score_count, len(all_scores), 15)

    top_items = all_scores[:adaptive_k]

    top_items.sort(key=lambda x: x[1])
    top_chunks = [item[2] for item in top_items]

    return " ".join(top_chunks)

def process_evidence(document, claim, top_k=8, nli_env="large", min_relevance=0.3):
    top_30_chunks = retrieve_top_k_chunks(document, claim, top_k=30, chunk_size=4, chunk_overlap=1)
    final_evidence = rerank_with_nli(top_30_chunks, claim, top_k=top_k, nli_env=nli_env, min_relevance=min_relevance)
    return final_evidence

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
                filtered = process_evidence(content, claim, top_k=8, nli_env="large")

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
    unload_bi_encoder()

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
            system_msg = """You are an expert investigative journalist and fact-checker writing for a major fact-checking organization. Your task is to write a comprehensive, authoritative fact-checking article that thoroughly examines a claim and justifies the verdict.

            ARTICLE STRUCTURE REQUIREMENTS:
            1. Start with a clear headline that includes the verdict (e.g., "Claim is FALSE — evidence shows...")
            2. Include a Summary section that gives a 2-3 sentence overview
            3. Provide Detailed Analysis with multiple subsections examining different aspects of the claim
            4. Include Context section if relevant (historical background, why the claim spread, etc.)
            5. End with a clear Conclusion that restates the verdict and main supporting points
            6. The article should be highly comprehensive and ensure every single piece of evidence is discussed in detail.

            CITATION RULES (STRICT — violating these will invalidate your article):
            1. You MUST cite sources inline for every factual claim using: (source: <url>)
            2. ONLY use URLs from the "PERMITTED CITATION URLS" list — do NOT invent or modify URLs
            3. Copy URLs exactly character-for-character as they appear in the evidence blocks
            4. For multiple sources in one sentence use: (source: <url1>; <url2>) with different URLs
            5. Do NOT cite sources that only contain noise, social media sharing buttons, or irrelevant content
            6. Do NOT make up facts — only state what is explicitly supported by the evidence provided

            HANDLING EVIDENCE:
            - If evidence is sparse or partially relevant: Focus on what CAN be verified and note limitations
            - If evidence is noisy (ads, navigation, irrelevant text): Extract and cite only the substantive factual content
            - If evidence contradicts itself: Present both sides and explain which is more credible and why
            - If no useful evidence for a URL: Simply don't cite it — never write (source: none) or similar

            begin EXAMPLE:
              Claim: "Austria bans Muslims from engaging in politics"
              Claimant: Social media users
              Verdict: misleading

              PERMITTED CITATION URLS:
                - https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack
                - https://www.barrons.com/news/austria-to-introduce-preventive-detention-for-terror-convicts-01605109204
                - https://www.barrons.com/news/vienna-gunman-had-macedonian-roots-tried-to-go-to-syria-minister-01604398810
                - https://perma.cc/KXR2-MRC5?type=image
                - https://perma.cc/B725-X8ED?type=image
                - https://perma.cc/Y2PF-6HHT?type=image
                - https://perma.cc/FDS3-8FKD?type=image

              Evidence:
              [Source URL: https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack]
              Austria announced plans to create a criminal offence of "political Islam" and introduce preventive detention for convicted terrorists. Chancellor Sebastian Kurz said the measures target people preparing the ground for terrorism. The proposals include simplifying procedures to shut down associations or mosques deemed involved in radicalisation, creating a central register of imams, and introducing preventive detention or electronic monitoring for convicted terrorists judged not fully deradicalised. The measures also include stripping dual citizens convicted of terrorism of Austrian citizenship and seizing assets of groups tied to extremism.

              [Source URL: https://www.barrons.com/news/austria-to-introduce-preventive-detention-for-terror-convicts-01605109204]
              Austria will introduce preventive detention for convicted terrorists and create criminal offenses for "political Islam" and religiously motivated extremism. The measures came after a deadly terror attack in Vienna. The government plans to bring proposals to parliament for shutting down associations or mosques playing a role in radicalisation and creating a register of imams.

              [Source URL: https://www.barrons.com/news/vienna-gunman-had-macedonian-roots-tried-to-go-to-syria-minister-01604398810]
              The Vienna attacker had prior conviction for attempting to join ISIL in Syria. The attack prompted government raids on associations with alleged links to extremist groups and announcement of tougher counter-terrorism measures.

              [Source URL: https://perma.cc/KXR2-MRC5?type=image]
              Archived social media post showing circulation of claim that Austria banned Muslims from politics.

              [Source URL: https://perma.cc/B725-X8ED?type=image]
              Archived social media post with similar claim about Austria banning Muslims from political participation.

              [Source URL: https://perma.cc/Y2PF-6HHT?type=image]
              Additional archived example of the viral claim spreading on social media.

              [Source URL: https://perma.cc/FDS3-8FKD?type=image]
              Further archived social media post containing the misleading claim.

              ARTICLE:
              ## Fact Check: Did Austria ban Muslims from engaging in politics?

              **Verdict: Misleading**

              Summary
              Social media posts claimed Austria banned Muslims from engaging in politics, with multiple archived examples of these posts circulating online (source: https://perma.cc/KXR2-MRC5?type=image; https://perma.cc/B725-X8ED?type=image; https://perma.cc/Y2PF-6HHT?type=image; https://perma.cc/FDS3-8FKD?type=image). In reality, following a deadly November 2020 attack in Vienna, the Austrian government proposed counter-terrorism measures targeting what it called "political Islam" and organizations linked to radicalisation — not a blanket ban on Muslims participating in politics. The proposals focused on criminalizing certain ideology-driven activities and did not prohibit Muslims from voting, running for office, or joining political parties (source: https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack; https://www.barrons.com/news/austria-to-introduce-preventive-detention-for-terror-convicts-01605109204).

              What the government actually proposed
              Chancellor Sebastian Kurz announced the government planned to create a criminal offence of "political Islam" to enable authorities to act against people viewed as preparing the ground for terrorism, even if they are not themselves directly involved in terrorist acts (source: https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack). The proposals included simplifying legal procedures for shutting down associations or mosques deemed to play a role in radicalisation, creating a central register of imams, and introducing preventive detention or electronic monitoring for people convicted of terror offences who are judged not fully deradicalised (source: https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack; https://www.barrons.com/news/austria-to-introduce-preventive-detention-for-terror-convicts-01605109204).

              The measures also included proposals to strip dual citizens convicted of terrorism of Austrian citizenship in certain cases and to seize assets of groups alleged to be tied to extremism (source: https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack). Importantly, these were proposals to be brought before parliament for debate and voting, not immediately enacted laws (source: https://www.barrons.com/news/austria-to-introduce-preventive-detention-for-terror-convicts-01605109204).

              What the proposals did NOT do
              None of the credible news reports indicate Austria introduced any law preventing Muslims as a religious group from voting, standing for office, joining political parties, or otherwise participating in democratic politics. The government's language and news coverage focused specifically on targeting an ideological current described as "political Islam" and on measures aimed at associations or individuals linked to radicalisation or terror offences — not on barring people from political participation based solely on their religious identity (source: https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack; https://www.barrons.com/news/austria-to-introduce-preventive-detention-for-terror-convicts-01605109204).

              Context and background
              The government package came in response to a terror attack in Vienna in November 2020, in which the attacker had a prior conviction for attempting to join ISIL in Syria (source: https://www.barrons.com/news/vienna-gunman-had-macedonian-roots-tried-to-go-to-syria-minister-01604398810). The attack prompted government raids on associations accused of links to extremist groups and triggered announcement of tougher counter-terrorism measures aimed at preventing radicalisation and future attacks (source: https://www.barrons.com/news/vienna-gunman-had-macedonian-roots-tried-to-go-to-syria-minister-01604398810; https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack).

              Conclusion — Final verdict: Misleading
              The Austrian government announced proposals targeting "political Islam," extremist associations, and individuals linked to radicalisation and terrorism — including measures to close certain mosques or associations, establish a register of imams, and enable preventive detention for convicted terrorists — but it did not impose any general ban on Muslims participating in democratic politics (source: https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack; https://www.barrons.com/news/austria-to-introduce-preventive-detention-for-terror-convicts-01605109204). Characterising these targeted counter-terrorism proposals as "banning Muslims from engaging in politics" fundamentally misrepresents their stated scope and intent, making the viral claim misleading (source: https://www.aljazeera.com/news/2020/11/11/austria-to-introduce-preventive-detention-after-deadly-attack).
            end EXAMPLE

            Now, apply this same thorough, structured approach to the following claim:"""

            user_msg = (
                f"Claim: {p['claim']}\n"
                f"Claimant: {claimant}\n"
                f"Verdict: {p['veracity']}\n\n"
                f"PERMITTED CITATION URLS (you may ONLY cite these exact URLs, copied character-for-character):\n"
                f"{valid_urls_list}\n\n"
                f"Evidence:\n{formatted_evidence}\n\n"
                f"Write a comprehensive fact-checking article strictly following the structure shown in the example:\n"
                f"1. Headline with claim\n"
                f"2. Verdict\n"
                f"3. Summary (2-3 sentences)\n"
                f"4. Detailed Analysis with subsections examining different aspects\n"
                f"5. Context section (if relevant)\n"
                f"6. Conclusion with final verdict and key points\n\n"
                f"CRITICAL REQUIREMENTS:\n"
                f"- Every factual sentence MUST be followed by inline citations: (source: <url>)\n"
                f"- ONLY cite URLs from the permitted list above — copy them exactly as shown\n"
                f"- If evidence is sparse or noisy, work with what you have and acknowledge limitations\n"
                f"- If evidence contradicts itself, present both sides and explain which is more credible\n"
                f"- Do NOT cite URLs that only contain irrelevant noise, ads, or navigation elements\n"
                f"- Do NOT invent facts not present in the evidence\n"
                f"- Be highly comprehensive and ensure every single piece of evidence is discussed in detail.\n\n"
                f"Think carefully before writing the final article.\n"
                f"Output your final fact-checking article starting exactly with the marker \"ARTICLE:\" followed by a newline. \n"
                f"Begin your article with a headline starting with \"## Fact Check:\"."
            )

            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ]

            final_prompt = _vllm_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True, #change to disable thinking
                thinking_budget=2048
                )
            prompts.append(final_prompt)

        # 2. Strict generation rules with balanced parameters for quality and diversity
        sampling_params = SamplingParams(
            temperature=0.2,
            max_tokens=8192,
            repetition_penalty=1.1,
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

                #ALWAYS strip preamble before the first ## heading, even after a split
                # The model often continues planning after ARTICLE: before the actual heading
                m = re.search(r'##\s', cleaned_text)
                if m and m.start() > 100:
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

                # Require BOTH a markdown heading AND minimum length AND no planning signatures
                planning_signatures = ['Subsection 1:', 'Citation Check:', 'Thinking Process:', '**Headline:** Needs']
                is_planning_leak = any(sig in cleaned_text[:800] for sig in planning_signatures)

                has_article = ('## ' in cleaned_text and 'Verdict' in cleaned_text) and not is_planning_leak
                if not has_article or len(cleaned_text) < 300 or is_planning_leak:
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

        # Handle any that STILL failed after max_retries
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
