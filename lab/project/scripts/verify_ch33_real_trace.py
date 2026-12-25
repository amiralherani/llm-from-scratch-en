"""Direct full-prefix numerical oracle of recorded CH33 val decisions.
Shares only CH30 filtering, not speculative engine/cache/acceptance helpers."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch
import run_ch30
import run_ch32
from arabic_llm.quantized_checkpoint import load_quantized_checkpoint
from arabic_llm.sampling import SamplingConfig,token_distribution
from arabic_llm.sft_checkpoint import model_digest

ROOT=Path(__file__).resolve().parents[1]
DRAFT_SHA="d5fbaee845d8cab2b72ccb8ce29cf6c1bc7b66ff8fad7ab92f84925c61644e2c"
DRAFT_MODEL_SHA="3d4408e7a443e63278811102f6af20322083b99f3c1753b3969e87f4735743d7"
ALPHA_ATOL=3e-4

def require(ok, why):
    if not ok: raise ValueError(why)

def generator(seed,domain):
    return torch.Generator(device="cpu").manual_seed(int.from_bytes(sha256(f"CH33/{seed}/{domain}".encode("ascii")).digest()[:8],"big"))

@torch.inference_mode()
def full_probs(model,ids,sampling,tokenizer):
    x=torch.tensor([ids],dtype=torch.long)
    logits=model(x,segment_ids=torch.zeros_like(x),position_ids=torch.arange(x.shape[1]).unsqueeze(0),
                 valid_mask=torch.ones_like(x,dtype=torch.bool))
    return token_distribution(logits[0,-1],sampling,pad_id=tokenizer.PAD_ID,bos_id=tokenizer.BOS_ID)

def verify(artifacts):
    run_ch32.load_config()
    cfg=run_ch30.load_config()
    target,tokenizer,_,records,prompts=run_ch30.prepare(cfg)
    source=ROOT/"artifacts/ch32_int4.ckpt"
    require(sha256(source.read_bytes()).hexdigest()==DRAFT_SHA,"draft identity")
    draft,_=load_quantized_checkpoint(source,model_config=target.config,bits=4,group_size=32,
        source_checkpoint_sha256=cfg["references"]["grpo_checkpoint"]["sha256"],source_model_sha256=cfg["model_sha256"],
        tokenizer_path=run_ch30.path(cfg,"tokenizer"))
    def guard():
        require(model_digest(target)==cfg["model_sha256"] and model_digest(draft)==DRAFT_MODEL_SHA,"model identity")
    target.eval();draft.eval();guard()
    rng=torch.get_rng_state().clone()
    rows=[json.loads(s) for s in (artifacts/"ch33_rollouts.jsonl").read_text().splitlines()]
    require(len(rows)==168 and all(r["split"]=="val" for r in rows),"val only")
    count={k:0 for k in ("rounds","draft_full_calls","draft_full_positions","target_full_calls","target_full_positions",
                         "draft_draws","draft_draw_matches","greedy_draft_decisions","greedy_target_decisions",
                         "sampled_acceptance_decisions","uniform_exact","correction_draws","correction_draw_matches",
                         "bonus_draws","bonus_draw_matches")}
    max_alpha_error=0.
    for row in rows:
        sampling=SamplingConfig(temperature=row["temperature"],top_k=row["top_k"],top_p=row["top_p"])
        greedy=sampling.temperature==0
        prefix=list(row["prompt_ids"])
        require(prefix==list(prompts[row["id"]]),"prompt")
        rd,ra,rt=(generator(row["seed"],d) for d in ("draft","accept","target"))
        for ev in row["events"]:
            count["rounds"]+=1
            c=ev["candidates"]; accepted=ev["accepted_count"];qs=[]
            require(len(prefix)==ev["prefix_length"],"prefix length")
            for i,token in enumerate(c):
                q=full_probs(draft,prefix+c[:i],sampling,tokenizer);qs.append(q)
                count["draft_full_calls"]+=1;count["draft_full_positions"]+=len(prefix)+i
                require(float(q[token])>0,"proposal outside full draft support")
                if greedy:
                    require(token==int(q.argmax()),"greedy draft")
                    count["greedy_draft_decisions"]+=1
                else:
                    count["draft_draws"]+=1
                    count["draft_draw_matches"]+=int(token==int(torch.multinomial(q,1,generator=rd)))
            for i in range(accepted+int(ev["correction_token"] is not None)):
                token=c[i];q=qs[i];p=full_probs(target,prefix+c[:i],sampling,tokenizer)
                count["target_full_calls"]+=1;count["target_full_positions"]+=len(prefix)+i
                if greedy:
                    ok=token==int(p.argmax())
                    count["greedy_target_decisions"]+=1
                else:
                    alpha=min(1.,float(p[token])/float(q[token]))
                    recorded=ev["acceptance_probabilities"][i]
                    u=float(torch.rand((),dtype=torch.float64,generator=ra))
                    require(u==ev["acceptance_uniforms"][i],"acceptance RNG mismatch")
                    count["uniform_exact"]+=1
                    max_alpha_error=max(max_alpha_error,abs(alpha-recorded))
                    require(abs(alpha-recorded)<=ALPHA_ATOL,"alpha numerical tolerance")
                    ok=u<alpha
                    count["sampled_acceptance_decisions"]+=1
                require(ok==(i<accepted),"full-prefix accept/reject mismatch")
                if not ok:
                    correction=ev["correction_token"]
                    if greedy:
                        require(correction==int(p.argmax()),"greedy correction")
                    else:
                        residual=(p-q).clamp_min(0)
                        require(float(residual[correction])>0,"correction outside full-prefix residual support")
                        ref=int(torch.multinomial(residual/residual.sum(),1,generator=rt))
                        count["correction_draws"]+=1;count["correction_draw_matches"]+=int(ref==correction)
            prefix+=c[:accepted]
            if ev["correction_token"] is not None: prefix.append(ev["correction_token"])
            if ev["bonus_token"] is not None:
                p=full_probs(target,prefix,sampling,tokenizer)
                count["target_full_calls"]+=1;count["target_full_positions"]+=len(prefix)
                bonus=ev["bonus_token"];require(float(p[bonus])>0,"bonus support")
                if greedy: require(bonus==int(p.argmax()),"greedy bonus")
                else:
                    count["bonus_draws"]+=1
                    count["bonus_draw_matches"]+=int(bonus==int(torch.multinomial(p,1,generator=rt)))
                prefix.append(bonus)
        require(prefix==row["prompt_ids"]+row["generated_ids"],"output reconstruction")
    guard();require(torch.equal(rng,torch.get_rng_state()),"global RNG mutated")
    return {"chapter":33,"status":"PASS","transcripts":len(rows),"alpha_atol":ALPHA_ATOL,"max_abs_alpha_error":max_alpha_error,
            "all_accept_reject_decisions_match":True,"all_proposals_and_corrections_within_full_reference_support":True,
            "counts":count,"rollouts_sha256":sha256((artifacts/"ch33_rollouts.jsonl").read_bytes()).hexdigest(),
            "scope":"Actual independent full-prefix target/draft logits on exact logged prefixes; shared CH30 filtering. Draw matches measured, not assumed. Does not prove exact FP32 distribution equality."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    r=verify(args.artifacts)
    args.output.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    print("PASS full prefix decisions",r["counts"],"max alpha error",r["max_abs_alpha_error"])
