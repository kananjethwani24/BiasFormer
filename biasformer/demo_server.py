"""Local, offline demonstration UI backed by the trained shared BiasFormer model."""
import argparse
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlparse, parse_qs
import torch
from biasformer.joint_data import JointCollator, read_jsonl
from biasformer.joint_model import load_model
from biasformer.joint_training import sha256, clean_json
from biasformer.bias_schema import BIAS_NAMES
from biasformer.person3_bridge import get_adapter

ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/'demo/web'


class DemoModel:
    def __init__(self,bundle):
        self.bundle=Path(bundle)
        self.manifest=json.loads((self.bundle/'demo.json').read_text(encoding='utf-8'))
        checkpoint=self.bundle/'model'
        actual=sha256(checkpoint/'joint.pt')
        if actual!=self.manifest['checkpoint_sha256']:
            raise ValueError('Demonstration checkpoint checksum differs from its manifest')
        self.tokenizer,self.model,self.metadata=load_model(checkpoint)
        self.model.eval()
        for filename,key in [('examples.json','examples_sha256'),('results.json','results_sha256')]:
            if sha256(self.bundle/filename)!=self.manifest[key]:
                raise ValueError(f'Demonstration artifact checksum differs: {filename}')
        self.examples=json.loads((self.bundle/'examples.json').read_text(encoding='utf-8'))
        self.results=json.loads((self.bundle/'results.json').read_text(encoding='utf-8'))
        if len({r['id'] for r in self.examples})!=len(self.examples):raise ValueError('Duplicate demo IDs')
        self.lookup={r['id']:r for r in self.examples}
        self.lock=threading.Lock();self.cache={}
        self.collator=JointCollator(self.tokenizer,self.model.joint_config.max_length,self.model.joint_config.cognitive)

    def status(self):
        return dict(ready=True,project='BiasFormer',checkpoint=self.manifest['checkpoint_sha256'][:12],
            model='ModernBERT-base',training=self.manifest['training'],dataset=self.manifest['dataset'],
            trained_tasks=self.model.trained_tasks,verification=self.manifest['verification'],
            example_count=len(self.examples))

    def public_examples(self):
        return [{k:r[k] for k in ('id','title','kind','subtitle')} for r in self.examples]

    def public_example(self,identifier):
        source=self.lookup[identifier]
        row=source['example']
        return dict(id=identifier,title=source['title'],subtitle=source['subtitle'],kind=source['kind'],
            inputs=row['inputs'],can_mask='modified_inputs' in row,assessment_bias=source.get('assessment_bias'),
            source=source['source'])

    def predict(self,identifier,masked=False):
        if identifier not in self.lookup:raise ValueError('Unknown example')
        start=time.perf_counter()
        with self.lock:
            key=(identifier,masked)
            if key in self.cache:
                return {**copy.deepcopy(self.cache[key]),'elapsed_ms':round((time.perf_counter()-start)*1000),
                        'execution':'Cached inference from this checkpoint'}
            source=self.lookup[identifier];row=copy.deepcopy(source['example'])
            if masked:
                if 'modified_inputs' not in row:raise ValueError('This example has no eligible preceding reward')
                row['inputs']=row['modified_inputs']
            row.pop('modified_inputs',None)
            # Labels are never passed into encoder or head inference.
            row.update(choice=None,reward=None,bias=[None]*4,intensity=[None]*4)
            batch=self.collator([row])
            self.model.eval()
            with torch.inference_mode():
                result=self.model(batch['input_ids'],batch['attention_mask'])
            probabilities=result['choice_logits'].softmax(-1)[0].tolist()
            inputs=row['inputs'];options=inputs['options']
            from biasformer.person2 import parse_options
            descriptions=parse_options('peterson',inputs['state']) if row['kind']=='choice' else {}
            bias=[]
            for i,name in enumerate(BIAS_NAMES):
                applicable=source.get('assessment_bias')==name
                trained=f'bias:{name}' in self.model.trained_tasks
                assessable=applicable and trained
                reason=('No validated individual labels' if name in ('anchoring','framing') else
                        'Not assessed in this task' if not applicable else 'Head not trained')
                bias.append(dict(name=name,available=assessable,
                    probability=float(result['bias'].cls_probs[0,i]) if assessable else None,
                    intensity=int(result['bias'].int_preds[0,i]) if assessable else None,
                    reason=None if assessable else reason))
            truth=source['example']
            response=dict(id=identifier,masked=masked,
                choice=[dict(key=k,description=descriptions.get(k,k),probability=probabilities[i]) for i,k in enumerate(options)],
                expected_reward=float(result['reward'][0]*self.model.reward_scale+self.model.reward_mean)
                    if row['kind']=='choice' and 'reward' in self.model.trained_tasks else None,
                bias=bias,checkpoint=self.manifest['checkpoint_sha256'][:12],
                elapsed_ms=round((time.perf_counter()-start)*1000),execution='Live model inference',
                observed_choice=truth['inputs']['options'][truth['choice']] if truth['choice'] is not None else None,
                observed_reward=truth['reward'],ground_truth_bias=truth['bias'],ground_truth_intensity=truth['intensity'],
                tokens=int(batch['attention_mask'].sum()))
            self.cache[key]=copy.deepcopy(response)
            return response


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,fmt,*args):
            print(time.strftime('%H:%M:%S'),fmt%args,flush=True)

        def send_json(self,value,status=200):
            data=json.dumps(clean_json(value),allow_nan=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(data)

        def do_GET(self):
            parsed=urlparse(self.path)
            try:
                if parsed.path=='/api/health':return self.send_json(dict(ready=True))
                if parsed.path=='/api/status':return self.send_json(app.status())
                if parsed.path=='/api/examples':return self.send_json(app.public_examples())
                if parsed.path=='/api/example':
                    identifier=parse_qs(parsed.query).get('id',[''])[0]
                    if identifier not in app.lookup:return self.send_json({'error':'Unknown example'},404)
                    return self.send_json(app.public_example(identifier))
                if parsed.path=='/api/results':
                    return self.send_json(app.results)
                static={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),
                        '/styles.css':('styles.css','text/css; charset=utf-8')}
                if parsed.path not in static:return self.send_json({'error':'Not found'},404)
                name,mime=static[parsed.path];data=(WEB/name).read_bytes()
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
                self.send_header('Cache-Control','no-cache');self.end_headers();self.wfile.write(data)
            except Exception:
                import traceback;traceback.print_exc()
                self.send_json({'error':'Unable to read the demonstration artifact'},500)

        def do_POST(self):
            if self.path=='/api/shutdown':
                try:
                    size=int(self.headers.get('Content-Length','0'))
                    if not 0<size<=1024:raise ValueError('Invalid shutdown request')
                    body=json.loads(self.rfile.read(size))
                    if body!={'checkpoint':app.manifest['checkpoint_sha256']}:
                        raise ValueError('Checkpoint identity does not match this server')
                    self.send_json({'stopped':True})
                    threading.Thread(target=self.server.shutdown,daemon=True).start()
                except (ValueError,json.JSONDecodeError) as exc:self.send_json({'error':str(exc)},400)
                return
            if self.path!='/api/predict':return self.send_json({'error':'Not found'},404)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4096:return self.send_json({'error':'Invalid request size'},400)
                body=json.loads(self.rfile.read(size))
                if set(body)-{'id','masked'} or not isinstance(body.get('id'),str) or not isinstance(body.get('masked',False),bool):
                    raise ValueError('Choose an example and an intervention mode')
                self.send_json(app.predict(body['id'],body.get('masked',False)))
            except (ValueError,KeyError,json.JSONDecodeError) as exc:self.send_json({'error':str(exc)},400)
            except Exception:
                import traceback;traceback.print_exc()
                self.send_json({'error':'Prediction failed; see the local server log'},500)
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',default=str(ROOT/'output/final/demo'))
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args();torch.set_num_threads(2)
    print('Loading trained BiasFormer checkpoint...',flush=True)
    app=DemoModel(args.bundle)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(app))
    print(f'BiasFormer ready at http://127.0.0.1:{args.port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
