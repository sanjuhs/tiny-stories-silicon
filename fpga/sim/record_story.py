"""Run a split-inference story through a simulator and record each comparison."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'arty'))
import host
from tokenizers import Tokenizer


def generate(args, model, project):
    tokenizer = Tokenizer.from_file(str(host.TOK_PATH))
    reference = host.W13IntegerChipModel()
    saved = np.fromfile(host.MODEL_ROOT / 'bos_logits_q11.i32', dtype='<i4')
    state, rng = model.init_state(), np.random.default_rng(args.seed)
    prompt = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    scores_hash, decisions, output = sha256(), [], []
    tid, count = 0, 0
    while len(output) < args.tokens:
        x, shift, _ = model.step_features(tid, state)
        scores = project(x, shift)
        host.compare(f"Request {count}", scores, reference.score_features(x, shift))
        if count == 0:
            host.compare("Saved starting scores", scores, saved)
        scores_hash.update(scores.tobytes())
        count += 1
        if count <= len(prompt):
            tid = prompt[count - 1]
            continue
        tid = host.sample(scores, rng)
        top = np.argsort(scores)[-8:][::-1]
        probs = np.exp((scores[top].astype(float) - scores.max()) / host.ONE / 0.85)
        probs /= probs.sum()
        def label(i):
            return tokenizer.decode([int(i)]) if i else '<end>'
        decisions.append(dict(request=count, chosen=tid, text=label(tid), shift=shift,
                              top=[[int(i), label(i), int(scores[i]), round(float(p), 7)]
                                   for i, p in zip(top, probs)]))
        if tid == 0:
            break
        output.append(tid)
        if len(output) % 32 == 0:
            print(f"Verified {count} requests, {len(output)} generated tokens", flush=True)
    result = dict(seed=args.seed, prompt=args.prompt, prompt_tokens=len(prompt),
                  story=tokenizer.decode(prompt + output), tokens=len(output), eos=tid == 0,
                  requests=count, compared=count*host.VOCAB, score_sha256=scores_hash.hexdigest(),
                  decisions=decisions)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f'PASS {count} requests / {count*host.VOCAB} scores, EOS={tid == 0}')
    print(result["story"])


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--sim', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--prompt', default='Once upon a time, there was a little robot named Chip.')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--tokens', type=int, default=210)
    parser.set_defaults(port=None)
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error('--tokens must be positive')
    return args


if __name__ == '__main__':
    args = arguments(__doc__)
    model = host.W13IntegerChipModel()
    with host.link(args) as stream:
        generate(args, model, lambda x, shift: host.project(stream, x, shift))
