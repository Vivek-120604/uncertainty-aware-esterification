"""Optional CUDA QLoRA training and stochastic prediction; never used by CPU demo."""
import argparse, json, re, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .core import read_rows, validate, write_rows, file_hash

SYSTEM='Predict the esterification yield as a single decimal fraction between 0 and 1. Output only the number.'
def prompt(r):
    return (f"Reaction type: {r['reaction_type']}; task descriptor: {r['task_descriptor']}; "
            f"temperature (C): {r['temperature_c']}; alcohol:acid molar ratio: {r['molar_ratio']}; "
            f"time (h): {r['time_h']}; enzyme: {r.get('enzyme') or 'none'}. Yield fraction?")
def messages(r): return [{'role':'system','content':SYSTEM},{'role':'user','content':prompt(r)}]
def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['train','predict']); p.add_argument('--data',required=True); p.add_argument('--model',required=True); p.add_argument('--revision',required=True,help='Immutable Hugging Face model commit hash'); p.add_argument('--out',required=True); p.add_argument('--adapter'); p.add_argument('--samples',type=int,default=5); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=2); p.add_argument('--batch-size',type=int,default=1); p.add_argument('--gradient-accumulation',type=int,default=8); a=p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}',a.revision): raise ValueError('Use an immutable 40-character model revision')
    if a.samples<2: raise ValueError('At least two samples needed')
    import torch, transformers, peft
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
    if not torch.cuda.is_available(): raise RuntimeError('QLoRA requires CUDA GPU and compatible bitsandbytes; no training or inference ran')
    set_seed(a.seed); rows=validate(read_rows(a.data)); tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision); tok.pad_token=tok.pad_token or tok.eos_token
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,quantization_config=quant,device_map='auto')
    if a.mode=='train':
        if a.adapter: raise ValueError('Do not pass adapter during training')
        model=prepare_model_for_kbit_training(model); model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
        examples=[]
        for r in rows:
            if r['split']!='train': continue
            prefix=tok.apply_chat_template(messages(r),tokenize=False,add_generation_prompt=True)
            full=tok.apply_chat_template(messages(r)+[{'role':'assistant','content':f"{float(r['yield_fraction']):.4f}"}],tokenize=False,add_generation_prompt=False)
            x=tok(full,add_special_tokens=False); n=len(tok(prefix,add_special_tokens=False)['input_ids']); x['labels']=[-100]*n+x['input_ids'][n:]
            if len(x['input_ids'])>512 or not any(v!=-100 for v in x['labels']): raise ValueError('Invalid or overlong training example')
            examples.append(x)
        if not examples: raise ValueError('No train records')
        def collate(batch):
            length=max(len(x['input_ids']) for x in batch); ids=[]; masks=[]; labels=[]
            for x in batch:
                pad=length-len(x['input_ids']); ids.append(x['input_ids']+[tok.pad_token_id]*pad); masks.append([1]*len(x['input_ids'])+[0]*pad); labels.append(x['labels']+[-100]*pad)
            return {'input_ids':torch.tensor(ids),'attention_mask':torch.tensor(masks),'labels':torch.tensor(labels)}
        args=TrainingArguments(output_dir=a.out,num_train_epochs=a.epochs,per_device_train_batch_size=a.batch_size,gradient_accumulation_steps=a.gradient_accumulation,learning_rate=2e-4,logging_steps=10,save_strategy='no',report_to='none',seed=a.seed,fp16=True,remove_unused_columns=False)
        model.config.use_cache=False; Trainer(model=model,args=args,train_dataset=examples,data_collator=collate).train(); model.save_pretrained(a.out); tok.save_pretrained(a.out)
        Path(a.out,'training_manifest.json').write_text(json.dumps({'model':a.model,'revision':a.revision,'data_sha256':file_hash(a.data),'seed':a.seed,'epochs':a.epochs,'batch_size':a.batch_size,'gradient_accumulation':a.gradient_accumulation,'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'utc':datetime.now(timezone.utc).isoformat()},indent=2))
    else:
        if a.adapter:
            manifest=json.loads(Path(a.adapter,'training_manifest.json').read_text())
            if manifest['data_sha256']!=file_hash(a.data) or manifest['model']!=a.model or manifest['revision']!=a.revision: raise ValueError('Adapter manifest mismatch')
            model=PeftModel.from_pretrained(model,a.adapter)
        model.eval(); result=[]
        for r in rows:
            if r['split']=='train': continue
            text=tok.apply_chat_template(messages(r),tokenize=False,add_generation_prompt=True); inputs=tok(text,return_tensors='pt').to(model.device); vals=[]
            for _ in range(a.samples):
                with torch.no_grad(): output=model.generate(**inputs,max_new_tokens=12,do_sample=True,temperature=.7,top_p=.9,pad_token_id=tok.pad_token_id)
                answer=tok.decode(output[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()
                if not re.fullmatch(r'(?:0(?:\.\d+)?|1(?:\.0+)?)',answer): raise ValueError(f'Invalid numeric generation for {r["task_id"]}/{r["candidate_id"]}: {answer!r}; inspect model, do not silently replace')
                vals.append(float(answer))
            result.append(dict(task_id=r['task_id'],candidate_id=r['candidate_id'],mean=float(np.mean(vals)),spread=float(np.std(vals,ddof=1))))
        write_rows(a.out,result); Path(a.out+'.manifest.json').write_text(json.dumps({'model':a.model,'revision':a.revision,'adapter':a.adapter,'data_sha256':file_hash(a.data),'samples':a.samples,'seed':a.seed,'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'prediction_sha256':file_hash(a.out)},indent=2))
if __name__=='__main__': main()
