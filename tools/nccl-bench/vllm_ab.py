#!/usr/bin/env python3
"""vLLM tensor parallelism with a chosen NCCL, for the nccl-vramshare fork's multi-process work.

  vllm_ab.py <model dir> <output json> [--tp 2] [--eager] [--prompts 48] [--words 1500] [--max-tokens 64]
  vllm_ab.py <model dir> <output json> --suite [--dtype float16]   (prefill, decode at batch 32 and 1, mixed: one start)

Offline vllm.LLM with tensor_parallel_size=N and the custom all-reduce off (it needs CUDA P2P), long synthetic
prompts (prefill-heavy: the prefill all-reduces are megabytes, the fork's DRM lane), temperature 0. Prints one JSON
line: time, tokens, tokens per second, and a hash of every generated text, for comparing NCCL builds answer by answer;
writes the texts to <output json>. NCCL: vLLM's workers load PyTorch's libnccl and vLLM's pynccl loads
VLLM_NCCL_SO_PATH; set both (LD_PRELOAD and VLLM_NCCL_SO_PATH) to the build under test.

--suite runs four workloads in one vLLM start, each after its own warm-up, and prints one RESULT line each:
  prefill   48 prompts of --words words (about 1,600 tokens), 1 token generated: prompt tokens per second
  decode32  32 short prompts, 512 tokens each (ignore_eos): generated tokens per second at batch 32
  decode1   one short prompt, 256 tokens (ignore_eos), three times: single-stream tokens per second, ms per token
  mixed     48 long prompts, 64 tokens each (the first comparison's workload): all tokens per second
Prefix caching is off in the suite (the same prompts come twice; with it, the second pass is cached).
"""
import argparse, hashlib, json, os, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('out')
    ap.add_argument('--tp', type=int, default=2)
    ap.add_argument('--eager', action='store_true')
    ap.add_argument('--prompts', type=int, default=48)
    ap.add_argument('--words', type=int, default=1500)
    ap.add_argument('--max-tokens', type=int, default=64)
    ap.add_argument('--max-num-seqs', type=int, default=0, help='0 = vLLM default; 1 = one sequence at a time')
    ap.add_argument('--ignore-eos', action='store_true')
    ap.add_argument('--suite', action='store_true')
    ap.add_argument('--dtype', default='auto', help='float16 for cards without bf16 (V100, RTX 20xx)')
    ap.add_argument('--gpu-mem', type=float, default=0.6)
    ap.add_argument('--attention-backend', default='', help='e.g. TRITON_ATTN: vLLM picks FlashAttention from the first '
                    'GPU, which fails on a Turing card beside an Ampere one ("FlashAttention only supports Ampere GPUs")')
    ap.add_argument('--external-launcher', action='store_true',
                    help='one process per GPU started by hand (RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR, MASTER_PORT; '
                    'vLLM\'s external_launcher), so that each process can have its own environment; rank 0 prints')
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    words = ('the river carried silt from the northern hills past seven villages whose mills ground barley and rye '
             'until the spring floods of that year changed its course and the farmers moved their fields east').split()
    prompts = [f'Document {i}: ' + ' '.join(words[(i * 7 + j * 3) % len(words)] for j in range(args.words)) +
               '\nIn one sentence, what happened to the river?' for i in range(args.prompts)]
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, disable_custom_all_reduce=True, enforce_eager=args.eager,
              gpu_memory_utilization=args.gpu_mem, max_model_len=8192, seed=0, dtype=args.dtype,
              # the suite runs the same long prompts twice: no prefix cache, every prompt computed
              **({'enable_prefix_caching': False} if args.suite else {}),
              **({'attention_backend': args.attention_backend} if args.attention_backend else {}),
              **({'max_num_seqs': args.max_num_seqs} if args.max_num_seqs else {}),
              **({'distributed_executor_backend': 'external_launcher'} if args.external_launcher else {}))
    if args.suite:
        return suite(llm, prompts, args)
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=0, ignore_eos=args.ignore_eos)
    llm.generate(prompts[:2], sp, use_tqdm=False)  # warm-up
    t0 = time.time()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.time() - t0
    nin = sum(len(o.prompt_token_ids) for o in outs)
    nout = sum(len(o.outputs[0].token_ids) for o in outs)
    texts = [o.outputs[0].text for o in outs]
    h = hashlib.sha256(json.dumps(texts).encode()).hexdigest()[:16]
    if os.environ.get('RANK', '0') != '0':
        return
    json.dump(texts, open(args.out, 'w'), indent=0)
    print('RESULT ' + json.dumps({'seconds': round(dt, 3), 'prompt_tokens': nin, 'generated_tokens': nout,
                                  'tokens_per_s': round((nin + nout) / dt, 1), 'prompt_tokens_per_s': round(nin / dt, 1),
                                  'answers_sha256': h, 'eager': args.eager, 'tp': args.tp,
                                  'batch_invariant': os.environ.get('VLLM_BATCH_INVARIANT', '0'),
                                  'max_num_seqs': args.max_num_seqs}), flush=True)


def suite(llm, long_prompts, args):
    from vllm import SamplingParams
    short = [f'Write a long story about a lighthouse keeper number {i} and the storms of the northern sea.'
             for i in range(32)]
    work = [('prefill', long_prompts, SamplingParams(temperature=0, max_tokens=1, seed=0), 1),
            ('decode32', short, SamplingParams(temperature=0, max_tokens=512, seed=0, ignore_eos=True), 1),
            ('decode1', short[:1], SamplingParams(temperature=0, max_tokens=256, seed=0, ignore_eos=True), 3),
            ('mixed', long_prompts, SamplingParams(temperature=0, max_tokens=64, seed=0), 1)]
    every = {}
    for name, ps, sp, reps in work:
        llm.generate(ps[:2], sp, use_tqdm=False)  # warm-up for this shape
        dts, outs = [], None
        for _ in range(reps):
            t0 = time.time()
            outs = llm.generate(ps, sp, use_tqdm=False)
            dts.append(time.time() - t0)
        dt = sorted(dts)[len(dts) // 2]
        nin = sum(len(o.prompt_token_ids) for o in outs)
        nout = sum(len(o.outputs[0].token_ids) for o in outs)
        texts = [o.outputs[0].text for o in outs]
        every[name] = texts
        h = hashlib.sha256(json.dumps(texts).encode()).hexdigest()[:16]
        r = {'workload': name, 'seconds': round(dt, 3), 'prompts': len(ps), 'prompt_tokens': nin, 'generated_tokens': nout,
             'prompt_tokens_per_s': round(nin / dt, 1), 'generated_tokens_per_s': round(nout / dt, 1),
             'tokens_per_s': round((nin + nout) / dt, 1), 'answers_sha256': h, 'tp': args.tp, 'eager': args.eager,
             'dtype': args.dtype, 'attention_backend': args.attention_backend or 'auto', 'batch_invariant': os.environ.get('VLLM_BATCH_INVARIANT', '0')}
        if name == 'decode1':
            r['ms_per_token'] = round(dt * 1000 / max(nout, 1), 2)
        if os.environ.get('RANK', '0') == '0':
            print('RESULT ' + json.dumps(r), flush=True)
    if os.environ.get('RANK', '0') == '0':
        json.dump(every, open(args.out, 'w'), indent=0)


if __name__ == '__main__':
    main()
