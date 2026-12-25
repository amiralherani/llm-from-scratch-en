"""CH38: three runnable examples from the chapter's text."""
from pathlib import Path
import torch
from arabic_llm.ch38_budget import estimate_training_budget
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import packed_causal_mask
from ar import ar  # Arabic data by its Latin name: project/src/ar.json
ROOT = Path(__file__).resolve().parents[1]
assert (2*10+4*30)/(10+30) == 3.5
print("weighted_loss = 3.5: PASS")
c = ModelConfig.from_json(ROOT/"artifacts/ch38/model_config.json")
tok = c.validate_tokenizer(ROOT/"artifacts/ch38/tokenizer.json")
b = estimate_training_budget(c,batch_size=2,sequence_length=128)
assert b.unique_parameters == c.vocab_size*c.d_model+4*196864+128
assert tok.decode(tok.encode(ar("ch38_book_examples_14"))) == ar("ch38_book_examples_14")
print(f"actual_V={c.vocab_size}; parameters={b.unique_parameters}: PASS")
ids=torch.tensor([[0,0,1,1,-1]])
m=packed_causal_mask(ids)
expected=torch.tensor([[1,0,0,0,0],[1,1,0,0,0],[0,0,1,0,0],[0,0,1,1,0],[0,0,0,0,0]],dtype=torch.bool)
assert m.shape==(1,1,5,5) and torch.equal(m[0,0],expected)
print("packed_keep_mask [1,1,5,5]: PASS")
