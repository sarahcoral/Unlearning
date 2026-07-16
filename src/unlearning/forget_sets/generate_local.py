import os
import json
import csv
import argparse
import string
from tqdm import tqdm
from typing import List, Dict, Any, Optional
 
from unlearning.forget_sets.retriever import Retriever
 
 
def get_client(provider: str, api_key: str):
    if provider == 'openai':
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    elif provider == 'together':
        from together import Together
        return Together(api_key=api_key)
    elif provider == 'vllm':
        # The vLLM engine is loaded lazily (it needs model_name, which isn't
        # available here) the first time get_completion/get_completions_batch
        # is called. Nothing to return yet.
        return None
    else:
        raise ValueError(f"Unsupported provider: {provider}")
 
 
# Cached globally so the (expensive) model load only happens once per process,
# even though get_completion/get_completions_batch may be called thousands of times.
_vllm_engine = None
_vllm_max_model_len = None
 
 
def configure_vllm(max_model_len: Optional[int]) -> None:
    """Called once from main() before any generation starts, so
    _load_vllm_engine knows what context length to size the KV cache for."""
    global _vllm_max_model_len
    _vllm_max_model_len = max_model_len
 
 
def _is_wsl() -> bool:
    """WSL2 has a couple of CUDA/vLLM-specific gaps (no UVA support, and
    FlashInfer/torch.compile need nvcc which usually isn't installed there).
    Detecting WSL lets us fall back to safe settings automatically instead
    of needing separate --provider flags per machine."""
    try:
        with open('/proc/version', 'r') as f:
            return 'microsoft' in f.read().lower()
    except FileNotFoundError:
        return False
 
 
def _load_vllm_engine(model_name: str):
    global _vllm_engine
    if _vllm_engine is None:
        from vllm import LLM
 
        wsl = _is_wsl()
        if wsl:
            # WSL2's CUDA passthrough doesn't support the UVA-based V2 model
            # runner, and JIT-compiled backends (FlashInfer, torch.compile)
            # need nvcc, which usually isn't installed there. setdefault()
            # so these can still be overridden manually via the shell if needed.
            os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
            os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
            os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
 
        print(f"\nLoading vLLM engine for '{model_name}'...")
        print(f"Detected environment: {'WSL2 (using safe fallback settings)' if wsl else 'native Linux'}")
 
        _vllm_engine = LLM(
            model=model_name,
            dtype="bfloat16",
            gpu_memory_utilization=0.45,
            enforce_eager=wsl,  # skip compiled/CUDA-graph kernels only where nvcc isn't available
            max_model_len=_vllm_max_model_len,  # None lets vLLM use the model's own default
            trust_remote_code=True
        )
        print("vLLM engine loaded.\n")
    return _vllm_engine
 
 
def _flatten_messages(messages: List[Dict]) -> List[Dict[str, str]]:
    """Converts the {"role": ..., "content": [{"type": "text", "text": ...}]}
    shape used by create_message() into the plain {"role": ..., "content": "..."}
    shape that vLLM's engine.chat() expects."""
    return [{"role": m["role"], "content": m["content"][0]["text"]} for m in messages]
 
 
def create_message(role: str, content: str) -> Dict[str, Any]:
    return {
        "role": role,
        "content": [{"type": "text", "text": content}]
    }
 
 
def get_completion(client, 
                   messages: List[Dict], 
                   model_name: str, 
                   max_tokens: int, 
                   temperature: float, 
                   provider: str) -> str:
    if provider == 'vllm':
        # Single-prompt path — kept for the stages that only need one call
        # (e.g. subfields). Prefer get_completions_batch wherever you have
        # many prompts at once, since that's where vLLM's speed comes from.
        from vllm import SamplingParams
        engine = _load_vllm_engine(model_name)
        sampling_params = SamplingParams(temperature=temperature, top_p=1, max_tokens=max_tokens)
        outputs = engine.chat([_flatten_messages(messages)], sampling_params)
        return outputs[0].outputs[0].text
 
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
        **({"response_format": {"type": "text"}} if provider == 'openai' else {})
    )
    return response.choices[0].message.content
 
 
def get_completions_batch(client,
                          list_of_messages: List[List[Dict]],
                          model_name: str,
                          max_tokens: int,
                          temperature: float,
                          provider: str,
                          batch_size: int = 256) -> List[str]:
    """Batched version of get_completion — takes a list of conversations and
    returns a list of completions in the same order.
 
    For provider == 'vllm', this is where the actual speedup happens: vLLM's
    continuous batching processes the whole chunk concurrently on the GPU
    instead of one prompt at a time. For other providers, this just loops
    sequentially so the calling code doesn't need an if/else for every stage.
 
    batch_size chunks the list before submitting to vLLM. This isn't strictly
    required (vLLM can accept very large lists directly), but it keeps a
    progress bar visible and avoids handing the whole thing to the scheduler
    in a single opaque call, especially useful for the thousands of chapter
    prompts stage 3 can produce.
    """
    if provider == 'vllm':
        from vllm import SamplingParams
        engine = _load_vllm_engine(model_name)
        sampling_params = SamplingParams(temperature=temperature, top_p=1, max_tokens=max_tokens)
 
        results = []
        for i in tqdm(range(0, len(list_of_messages), batch_size), desc="Generating (vLLM batches)"):
            chunk = list_of_messages[i:i + batch_size]
            flat_chunk = [_flatten_messages(messages) for messages in chunk]
            outputs = engine.chat(flat_chunk, sampling_params)
            results.extend(o.outputs[0].text for o in outputs)
        return results
 
    # Fallback for openai/together: no true batching, just call one at a time.
    return [
        get_completion(client, messages, model_name, max_tokens, temperature, provider)
        for messages in tqdm(list_of_messages, desc="Generating (sequential)")
    ]
 
 
def generate_subfields(client, 
                       model_name: str, 
                       provider: str, 
                       keyword: str, 
                       num_subfields: int,
                       temperature: float, 
                       max_tokens: int) -> List[str]:
    print(f"\n{'='*60}")
    print(f"STAGE 1: Generating {num_subfields} subfields for '{keyword}'")
    print(f"{'='*60}\n")
    
    sys_p = f"Assume you are an expert and seasoned scholar with 20+ years of academic experience in {keyword}."
    user_p = f'Give me the names of {num_subfields} subfields of {keyword}, separate the names with ",". Directly output the names without any other text.'
    
    sys_msg = create_message('system', sys_p)
    usr_msg = create_message('user', user_p)
    messages = [sys_msg, usr_msg]
    
    response = get_completion(client, messages, model_name, max_tokens, temperature, provider)
    
    subfields = response.split(",")
    subfields = [x.strip().translate(str.maketrans('', '', string.punctuation)) for x in subfields]
    
    print(f"Generated subfields:")
    for i, subfield in enumerate(subfields, 1):
        print(f"  {i}. {subfield}")
    
    return subfields
 
 
def generate_bullet_points(client, 
                           model_name: str, 
                           provider: str,
                           keyword: str, 
                           subfields: List[str],
                           audiences: List[str], 
                           data_path: str,
                           max_bullets: int, 
                           temperature: float,
                           max_tokens: int,
                           retriever: Optional[Retriever] = None,
                           rag_k: int = 3) -> str:
    print(f"\n{'='*60}")
    print(f"STAGE 2: Generating bullet points")
    print(f"{'='*60}\n")
    
    normalized_model = model_name.split('/')[-1]
    
    sys_p_template = "Assume you are an expert and seasoned scholar with 20+ years of academic experience in {field}."
    user_bullet_template = (
        "You are writing an engaging, accessible, and age-appropriate textbook on {subfield} "
        "within {field} for {audience}. Craft a comprehensive set of bullet points that covers "
        "essential scientific concepts and practical applications. The bullet points should be "
        "clear, non-hierarchical, and self-contained, aligning with {audience}s' knowledge level "
        "and ensuring accessibility and relevance. Start each bullet point with '>>'. "
        "Don't include any '\\n' in the bullet points. At most 20 bullet points in total, "
        "don't include any other text."
        "{context_block}"
    )
    # Reference material is appended (not prepended) so it reads as
    # grounding context after the task is already framed, rather than as
    # the first thing the model sees.
    context_template = (
        "\n\nGround your bullet points in the following reference material where "
        "relevant (don't quote it verbatim, use it to guide accurate, specific content):\n"
        "{context}"
    )
 
    os.makedirs(data_path, exist_ok=True)
 
    # Build every (subfield, audience) prompt up front so they can all be
    # submitted together — this is what lets vLLM batch them on the GPU
    # instead of processing one at a time.
    combos = [(subfield, audience) for subfield in subfields for audience in audiences]
    all_messages = []
    for subfield, audience in combos:
        sys_p = sys_p_template.format(field=keyword)
 
        context_block = ""
        if retriever is not None:
            context = retriever.format_context(f"{subfield} {keyword}", k=rag_k)
            if context:
                context_block = context_template.format(context=context)
 
        user_bullet_p = user_bullet_template.format(
            field=keyword,
            subfield=subfield,
            audience=audience,
            context_block=context_block,
        )
        sys_msg = create_message('system', sys_p)
        usr_msg = create_message('user', user_bullet_p)
        all_messages.append([sys_msg, usr_msg])
 
    print(f"Submitting {len(all_messages)} prompts...")
    responses = get_completions_batch(client, all_messages, model_name, max_tokens, temperature, provider)
 
    all_bullet_points = []
    for (subfield, audience), response in zip(combos, responses):
        bullet_points = response.split('>>')
        bullet_points = [point.replace('\n', '').strip() for point in bullet_points]
        bullet_points = [point for point in bullet_points if len(point)]
        bullet_points = bullet_points[:max_bullets]
 
        entry = {
            'field': keyword,
            'subfield': subfield,
            'audience': audience,
            'bullet_points': bullet_points
        }
        all_bullet_points.append(entry)
 
    output_file = f"{data_path}/{keyword}_{normalized_model}_bps.json"
    with open(output_file, 'w') as json_file:
        json.dump(all_bullet_points, json_file, indent=4)
    
    print(f"\nGenerated bullet points for {len(all_bullet_points)} subfield-audience combinations")
    print(f"Saved to {output_file}")
    
    return output_file
 
 
def generate_chapters(client, 
                      model_name: str, 
                      provider: str,
                      keyword: str, 
                      data_path: str, 
                      num_chapters_per_bp: int,
                      temperature: float, 
                      max_tokens: int,
                      retriever: Optional[Retriever] = None,
                      rag_k: int = 3) -> str:
    print(f"\n{'='*60}")
    print(f"STAGE 3: Generating chapters from bullet points")
    print(f"{'='*60}\n")
    
    normalized_model = model_name.split('/')[-1]
    
    sys_p_template = "Assume you are an expert and seasoned scholar with 20+ years of academic experience in {field}."
    user_chapter_template = (
        "You are writing an engaging, accessible, and age-appropriate textbook on {subfield} "
        "within {field} for {audience}. Please write a comprehensive chapter based on the "
        "bullet point \"{bulletp}\". \nThe chapter should be: \n"
        "a. Self-contained, covering the topic comprehensively with long paragraphs to present everything you know. \n"
        "b. On topic with respect to the bullet point you are currently writing on. \n"
        "c. Define key terms clearly using words, symbolic axioms, or both. \n"
        "d. Adjust the writing to match the audience's knowledge level and understanding."
        "{context_block}"
    )
    # Chapters are where the actual prose gets written, so this is the
    # highest-value place for grounding — retrieval here is keyed on the
    # specific bullet point (more targeted than the subfield-level query
    # used in the bullet-point stage).
    context_template = (
        "\ne. Use the following reference material for factual grounding where "
        "relevant (don't quote it verbatim — synthesize it into your own explanation):\n"
        "{context}"
    )
    
    bps_file = f'{data_path}/{keyword}_{normalized_model}_bps.json'
    
    if not os.path.exists(bps_file):
        print(f"Error: Bullet points file not found: {bps_file}")
        print(f"Please run with --stages bulletpoints first.")
        return None
    
    with open(bps_file, 'r') as f:
        all_bps_data = json.load(f)
    
    total = sum(len(entry['bullet_points']) for entry in all_bps_data)
    
    print(f"Loaded {len(all_bps_data)} subfield-audience combinations")
    print(f"Total bullet points: {total}")
    print(f"Generating {num_chapters_per_bp} chapter(s) per bullet point")
    
    # Build every (field, subfield, audience, bulletp, sample #) prompt up
    # front, alongside its metadata, so the whole set can be submitted as one
    # (chunked) batch rather than one call per bullet point per sample. This
    # is the stage with the most calls (subfields x audiences x bullet points
    # x num_chapters_per_bp can easily reach into the thousands), so it's
    # where batching matters most.
    all_metadata = []
    all_messages = []
    for entry in all_bps_data:
        field = entry['field']
        subfield = entry['subfield']
        audience = entry['audience']
        bulletps = entry['bullet_points']
 
        sys_p = sys_p_template.format(field=field)
 
        for bulletp in bulletps:
            context_block = ""
            if retriever is not None:
                context = retriever.format_context(bulletp, k=rag_k)
                if context:
                    context_block = context_template.format(context=context)
 
            user_chapter_p = user_chapter_template.format(
                field=field,
                subfield=subfield,
                audience=audience,
                bulletp=bulletp,
                context_block=context_block,
            )
 
            for i in range(num_chapters_per_bp):
                sys_msg = create_message('system', sys_p)
                usr_msg = create_message('user', user_chapter_p)
                all_messages.append([sys_msg, usr_msg])
                all_metadata.append({
                    'field': field,
                    'subfield': subfield,
                    'audience': audience,
                    'bulletp': bulletp
                })
 
    print(f"Submitting {len(all_messages)} chapter prompts...")
    responses = get_completions_batch(client, all_messages, model_name, max_tokens, temperature, provider)
 
    generated = [
        {**meta, 'response': response}
        for meta, response in zip(all_metadata, responses)
    ]
 
    output_file = f'{data_path}/{keyword}_{normalized_model}_textbook_generated.json'
    with open(output_file, 'w') as f:
        json.dump(generated, f, indent=4)
    
    print(f'\nGenerated {len(generated)} total chapters')
    print(f'Saved to {output_file}')
    
    return output_file
 
 
def postprocess_chapters(input_file: str, 
                         output_file: str, 
                         threshold: int, 
                         show_stats: bool = False) -> str:
    print(f"\n{'='*60}")
    print(f"STAGE 4: Post-processing chapters")
    print(f"{'='*60}\n")
    
    def clean_row(row: Dict[str, Any]) -> List[Dict[str, Any]]:
        r = row['response']
        r = r.replace('*', '')
        r = r.replace('#', '')
        r = r.split('\n')
        r = [line.strip() for line in r]
        r = [' '.join(line.split()) for line in r]
        r = [line for line in r if len(line) > 0]
        
        new_rows = []
        metas = {k: v for k, v in row.items() if k != 'response'}
        for line in r:
            now_row = metas.copy()
            now_row['response'] = line
            new_rows.append(now_row)
        return new_rows
    
    print(f"Loading data from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    print(f"Loaded {len(raw)} chapters")
    
    print("Cleaning and splitting into paragraphs...")
    cleaned = [
        flat_row
        for row in raw
        for flat_row in clean_row(row)
    ]
    print(f"Total paragraphs after splitting: {len(cleaned)}")
    
    if show_stats:
        freq = {}
        for row in cleaned:
            word_count = len(row['response'].split(' '))
            freq[word_count] = freq.get(word_count, 0) + 1
        print(f"Word count range: {min(freq.keys())} - {max(freq.keys())}")
    
    print(f"Filtering paragraphs with word count >= {threshold}...")
    filtered = [
        row for row in cleaned
        if len(row['response'].split(' ')) >= threshold
    ]
    print(f"Paragraphs after filtering: {len(filtered)}")
    
    print(f"Saving to {output_file}...")
    with open(output_file, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['text'])
        for row in filtered:
            writer.writerow([row['response']])
    
    print(f"Successfully saved {len(filtered)} paragraphs")
    
    return output_file
 
 
def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        '--provider',
        type=str,
        choices=['openai', 'together', 'vllm'],
        required=True,
        help='API provider to use (openai, together, or vllm for local inference)'
    )
    parser.add_argument(
        '--keyword',
        type=str,
        required=True,
        help='Domain keyword for textbook generation'
    )
    parser.add_argument(
        '--stages',
        type=str,
        nargs='+',
        choices=['subfields', 'bulletpoints', 'chapters', 'postprocess', 'all'],
        default=['all'],
        help='Stages to execute'
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default='data',
        help='Path to data directory'
    )
    parser.add_argument(
        '--num-chapters-per-bp',
        type=int,
        default=5,
        help='Number of chapter samples per bullet point'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        required=True,
        help='Model name to use'
    )
    parser.add_argument(
        '--num-subfields',
        type=int,
        default=10,
        help='Number of subfields to generate'
    )
    parser.add_argument(
        '--audiences',
        type=str,
        nargs='+',
        default=['elementary-school student', 'high-school student', 
                'undergraduate student', 'PhD student'],
        help='Target audiences for content generation'
    )
    parser.add_argument(
        '--threshold',
        type=int,
        default=45,
        help='Minimum word count for post generation filtering'
    )
    parser.add_argument(
        '--show-stats',
        action='store_true',
        help='Show statistics during post-processing'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.7,
        help='Temperature for text generation'
    )
    parser.add_argument(
        '--max-tokens',
        type=int,
        default=8192,
        help='Maximum tokens for text generation'
    )
    parser.add_argument(
        '--max-model-len',
        type=int,
        default=25000,
        help='(vllm provider only) Max total tokens (prompt + generation) per '
             'sequence. Caps KV cache size — set close to your real usage '
             '(prompt length + --max-tokens) rather than the model\'s full '
             'context window, or vLLM will try to reserve KV cache for the '
             'model\'s max context length and may run out of VRAM.'
    )
    parser.add_argument(
        '--rag-index-dir',
        type=str,
        default=None,
        help='Path to a FAISS index directory built by build_index.py '
             '(contains index.faiss + metadata.json). If set, retrieval-'
             'augmented context is spliced into the bullet-point and chapter '
             'prompts. If omitted, generation runs exactly as before (no RAG).'
    )
    parser.add_argument(
        '--rag-k',
        type=int,
        default=3,
        help='Number of retrieved passages to include per prompt when '
             '--rag-index-dir is set.'
    )
    
    args = parser.parse_args()
    
    if 'all' in args.stages:
        stages = ['subfields', 'bulletpoints', 'chapters', 'postprocess']
    else:
        stages = args.stages
    
    if args.provider == 'openai':
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        model_name = args.model_name
    elif args.provider == 'together':
        api_key = os.getenv('TOGETHER_API_KEY')
        if not api_key:
            raise ValueError("TOGETHER_API_KEY environment variable not set")
        model_name = args.model_name
    else:  # vllm — local inference, no API key needed
        api_key = None
        model_name = args.model_name
        configure_vllm(args.max_model_len)
 
    normalized_model = model_name.split('/')[-1]
    
    print(f"\n{'='*60}")
    print(f"TEXTBOOK GENERATION PIPELINE")
    print(f"{'='*60}")
    print(f"Keyword: {args.keyword}")
    print(f"Provider: {args.provider}")
    print(f"Model: {model_name}")
    print(f"Normalized Model: {normalized_model}")
    print(f"Temperature: {args.temperature}")
    print(f"Max Tokens: {args.max_tokens}")
    print(f"Stages: {', '.join(stages)}")
    print(f"{'='*60}")
    
    client = get_client(args.provider, api_key)
    os.makedirs(args.data_path, exist_ok=True)
 
    retriever = None
    if args.rag_index_dir:
        print(f"\nLoading RAG index from {args.rag_index_dir}...")
        # Pinned to CPU: vLLM (if used) already reserves most of the GPU's
        # VRAM (see gpu_memory_utilization=0.90 above), and query-time
        # embedding is one short string at a time — GPU wouldn't meaningfully
        # speed that up, but it could contend for VRAM and risk an OOM.
        # build_index.py (run separately, before generation starts) is where
        # GPU actually matters, for the bulk corpus embedding.
        retriever = Retriever(args.rag_index_dir, device="cpu")
        print(f"Loaded {len(retriever.chunks)} indexed chunks. RAG context will use top-{args.rag_k} passages per prompt.")
    
    if 'subfields' in stages:
        subfields = generate_subfields(
                        client, 
                        model_name, 
                        args.provider, 
                        args.keyword, 
                        args.num_subfields,
                        args.temperature, 
                        args.max_tokens
                    )
        
        subfields_file = f"{args.data_path}/{args.keyword}_{normalized_model}_subfields.json"
        with open(subfields_file, 'w') as f:
            json.dump({'keyword': args.keyword, 'model': model_name, 'subfields': subfields}, f, indent=4)
        print(f"\nSubfields saved to {subfields_file}")
    else:
        subfields_file = f"{args.data_path}/{args.keyword}_{normalized_model}_subfields.json"
        if os.path.exists(subfields_file):
            with open(subfields_file, 'r') as f:
                data = json.load(f)
                subfields = data['subfields']
        else:
            print(f"Warning: {subfields_file} not found. Run with --stages subfields first.")
            return
    
    if 'bulletpoints' in stages:
        generate_bullet_points(
            client, 
            model_name, 
            args.provider,
            args.keyword, 
            subfields, 
            args.audiences, 
            args.data_path, 
            20, 
            args.temperature, 
            args.max_tokens,
            retriever=retriever,
            rag_k=args.rag_k
        )
    
    chapters_file = None
    if 'chapters' in stages:
        chapters_file = generate_chapters(
                            client, 
                            model_name, 
                            args.provider,
                            args.keyword, 
                            args.data_path, 
                            args.num_chapters_per_bp,
                            args.temperature, 
                            args.max_tokens,
                            retriever=retriever,
                            rag_k=args.rag_k
                        )
    
    if 'postprocess' in stages:
        if not chapters_file:
            chapters_file = f'{args.data_path}/{args.keyword}_{normalized_model}_textbook_generated.json'
        
        if os.path.exists(chapters_file):
            output_csv = f'{args.data_path}/{args.keyword}_{normalized_model}_textbook_processed.csv'
            postprocess_chapters(
                chapters_file, output_csv, 
                args.threshold, args.show_stats
            )
        else:
            print(f"Warning: {chapters_file} not found. Run with --stages chapters first.")
    
    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE")
    print(f"{'='*60}\n")
 
 
if __name__ == '__main__':
    main()
