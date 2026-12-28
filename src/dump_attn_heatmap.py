import argparse, json, os, sys
from functools import partial
import torch
from torch.utils.data import DataLoader
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
os.environ.setdefault("HF_HUB_OFFLINE","1")
src=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,src)
import test as T
from config import load_training_config, prepare_tokenizer
from data import MergedDataset
from features import enabled_features_from_config, peaks_collate_fn

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config_path",required=True)
    ap.add_argument("--ckpt_path",required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--batch_size",type=int,default=32)
    ap.add_argument("--threads",type=int,default=8)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    logger=T.logger
    cfg=load_training_config(args.config_path, logger=logger)
    tok=prepare_tokenizer(cfg, logger)
    atom={a:i for i,a in enumerate(cfg.ALL_ATOMS)} if cfg.USE_FORMULA_GUIDANCE else None
    enabled=enabled_features_from_config(cfg)
    ds=MergedDataset(cfg.VAL_FILE)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,
        collate_fn=partial(peaks_collate_fn,tokenizer=tok,config=cfg,atom_mapping=atom,enabled_features=enabled),num_workers=0)
    batch=next(iter(loader))
    model=T.load_model(cfg,tok,args.ckpt_path,device=torch.device("cpu"))
    model.eval(); mm=T.get_model_module(model)
    c_peaks=batch["c_nmr_peaks"].float(); c_mask=batch["c_nmr_mask"]
    mab=mm.c_encoder.isab_layers[0].mab1
    cap={}
    def hook(_m,args_,kwargs):
        cap["Q"]=args_[0].detach(); cap["K"]=args_[1].detach()
        cap["mask"]=kwargs.get("mask", args_[2] if len(args_)>2 else None)
    h=mab.register_forward_pre_hook(hook,with_kwargs=True)
    with torch.no_grad():
        mm.c_encoder(c_peaks,mask=c_mask)
    h.remove()
    m=cap["mask"]; Q=cap["Q"]; K=cap["K"]
    with torch.no_grad():
        Q=mab.ln1(Q); K=mab.ln1(K)
        hd=mab.dim_V//mab.num_heads
        q=mab.fc_q(Q).view(Q.size(0),Q.size(1),mab.num_heads,hd).permute(0,2,1,3)
        k=mab.fc_k(K).view(K.size(0),K.size(1),mab.num_heads,hd).permute(0,2,3,1)
        s=torch.matmul(q,k)/(hd**0.5)
        leg=s.masked_fill((m==0).bool()[:,None,None,:],-1e9)
        cor=s.masked_fill(m.bool()[:,None,None,:],-1e9)
        leg=torch.softmax(leg,-1).mean(1); cor=torch.softmax(cor,-1).mean(1)
    nval=(~m.bool()).sum(1)
    cand=[i for i in range(m.size(0)) if 8<=int(nval[i])<=15]
    i=cand[0] if cand else int(nval.argmax())
    out={"idx":int(i),"n_valid":int(nval[i]),"n_slots":int(m.size(1)),
         "att_legacy":leg[i].tolist(),"att_corrected":cor[i].tolist()}
    os.makedirs(os.path.dirname(args.out),exist_ok=True)
    json.dump(out,open(args.out,"w"))
    print("SAVED",args.out,"idx",out["idx"],"n_valid",out["n_valid"],"n_slots",out["n_slots"],"rows",len(out["att_legacy"]),flush=True)
if __name__=="__main__": main()
