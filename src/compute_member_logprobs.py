import argparse, json, os, sys, time
import numpy as np, torch
from tqdm import tqdm
src=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,src)
import test as T
from config import load_training_config, prepare_tokenizer
from eval_tool import make_inputs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config_path",required=True)
    ap.add_argument("--ckpt_path",required=True)
    ap.add_argument("--pred_json",required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--batch_size",type=int,default=64)
    ap.add_argument("--threads",type=int,default=8)
    ap.add_argument("--device",default="cuda")
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    logger=T.logger
    cfg=load_training_config(args.config_path,logger=logger)
    cfg.TEST_BATCH_SIZE=args.batch_size
    tok=prepare_tokenizer(cfg,logger)
    preds=json.load(open(args.pred_json))
    preds=sorted(preds,key=lambda r:r["idx"])
    if args.limit: preds=preds[:args.limit]
    device=torch.device(args.device if (args.device!="cuda" or torch.cuda.is_available()) else "cpu")
    model=T.load_model(cfg,tok,args.ckpt_path,device=device); model.eval(); mm=T.get_model_module(model)
    enabled=T.resolve_enabled_features(T.parse_features("c_nmr,h_nmr,formula"),mm)
    loader=T.build_test_dataloader(cfg,tok,test_file="cache/test.pkl.lz4",enabled_features=enabled)
    max_len=cfg.MAX_SMILES_LENGTH_WITH_SPECIAL_TOKENS; pad=tok.vocab["<pad>"]; eos=tok.vocab["<eos>"]
    out=[]; n=0; t0=time.time()
    for batch in tqdm(loader):
        if args.limit and n>=args.limit: break
        bs0=len(batch["original_smiles"])
        use=bs0
        if args.limit: use=min(bs0,args.limit-n)
        if use<=0: break
        for k in list(batch.keys()):
            v=batch[k]
            if torch.is_tensor(v): batch[k]=v[:use]
            elif isinstance(v,list): batch[k]=v[:use]
        rows=preds[n:n+use]
        assert len(rows)==use, (len(rows),use,n)
        for j,r in enumerate(rows):
            assert r["idx"]==n+j, (r["idx"],n,j)
            assert r["original"]==batch["original_smiles"][j], (r["idx"],r["original"],batch["original_smiles"][j])
        seqs=[]
        for r in rows:
            s=r["greedy"]
            ids=tok.encode(s,max_length=cfg.MAX_SMILES_LENGTH,add_special_tokens=True)
            if len(ids)>max_len:
                ids=ids[:max_len-1]+[eos]
            seqs.append(ids+[pad]*(max_len-len(ids)))
        flat=torch.tensor(seqs,dtype=torch.long)
        inp={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in batch.items()}
        inp=make_inputs(inp,enabled)
        labels=flat.clone(); labels[labels==pad]=-100
        labels=labels.to(device); flat=flat.to(device)
        with torch.no_grad():
            outs=mm(c_peaks=inp["c_peaks"],h_features=inp["h_features"],formula_vector=inp["formula_vector"],
                    smiles_ids=labels,c_nmr_mask=inp["c_nmr_mask"],h_nmr_mask=inp["h_nmr_mask"])
            lp=torch.log_softmax(outs.logits.float(),dim=-1)
            mask=(flat!=pad)
            g=lp.gather(-1,flat.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            mean_lp=(g*mask).sum(-1)/mask.sum(-1).clamp(min=1)
        out.extend([{"idx":r["idx"],"original":r["original"],"greedy":r["greedy"],
                     "mean_logprob":float(x),"n_tokens":int(mk)} for r,x,mk in zip(rows,mean_lp.tolist(),mask.sum(-1).tolist())])
        n+=use
    json.dump(out,open(args.out,"w"))
    print("DONE",len(out),"device",device,"time",round(time.time()-t0,1),flush=True)
if __name__=="__main__": main()
