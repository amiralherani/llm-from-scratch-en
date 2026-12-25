"""Show theoretical sizes that can be reviewed, without allocating a weight."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from arabic_llm.ch38_budget import estimate_training_budget
from arabic_llm.model_config import ModelConfig

ROOT = Path(__file__).resolve().parents[1]

def reference_config() -> ModelConfig:
    p = json.loads((ROOT/'configs/reference.json').read_text(encoding='utf-8'))
    return ModelConfig(profile=p['profile'], vocab_size=p['target_vocab_size'],
                       context_length=p['context_length'], d_model=p['d_model'],
                       n_layers=p['n_layers'], n_q_heads=p['n_q_heads'],
                       n_kv_heads=p['n_kv_heads'], head_dim=p['head_dim'],
                       ffn_hidden_dim=p['ffn_hidden_dim'], binding_mode='design_only')

def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model-config', type=Path, default=ROOT/'artifacts/ch38/model_config.json')
    cli.add_argument('--batch-size', type=int, default=2)
    cli.add_argument('--sequence-length', type=int, default=128)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    actual = ModelConfig.from_json(args.model_config)
    profiles = [reference_config(), actual]
    if args.sequence_length > min(p.context_length for p in profiles):
        cli.error('sequence length must fit both profiles')
    report = {
        'scope': 'theoretical FP32 sizes; no measured memory or throughput',
        'reference_status': 'design_only_not_trained',
        'same_batch_comparison': [
            estimate_training_budget(p, batch_size=args.batch_size,
                                     sequence_length=args.sequence_length).to_dict()
            for p in profiles],
        'full_architectural_context_comparison': [
            estimate_training_budget(p, batch_size=1,
                                     sequence_length=p.context_length).to_dict()
            for p in profiles],
        'limitations': ['excludes activations, optimizer counters, masks, temporary buffers, allocator overhead',
                        'one attention score tensor, not attention memory peak',
                        'KV is stored tensor content for a single sequence, not process RSS',
                        'context limit is architectural, not measured long-context quality'],
    }
    raw = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)+'\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as f:
            f.write(raw)
    else:
        print(raw, end='')

if __name__ == '__main__':
    main()
