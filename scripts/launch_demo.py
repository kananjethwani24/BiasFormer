"""Launch the trained local demo and open it only after a readiness check."""
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT=Path(__file__).resolve().parents[1]
URL='http://127.0.0.1:8765'


def ready(expected):
    try:
        with urllib.request.urlopen(URL+'/api/status',timeout=2) as response:
            status=json.load(response)
        return status.get('project')=='BiasFormer' and status.get('checkpoint')==expected[:12]
    except Exception:return False


def main():
    bundle=ROOT/'output/final/demo'
    manifest=bundle/'demo.json'
    if not manifest.exists():
        print('The trained demonstration bundle is missing. Run Prepare_BiasFormer.bat first.')
        return 1
    expected=json.loads(manifest.read_text(encoding='utf-8'))['checkpoint_sha256']
    if '--stop' in sys.argv:
        if not ready(expected):print('No matching BiasFormer server is running.');return 0
        request=urllib.request.Request(URL+'/api/shutdown',data=json.dumps({'checkpoint':expected}).encode(),
                                       headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=10) as response:json.load(response)
        print('Stopped the BiasFormer demonstration server.');return 0
    if ready(expected):
        webbrowser.open(URL);print('Opened the running BiasFormer demonstration.');return 0
    log_path=ROOT/'output/final/demo_server.log';log_path.parent.mkdir(parents=True,exist_ok=True)
    with log_path.open('a',encoding='utf-8') as log:
        options={'creationflags':subprocess.CREATE_NO_WINDOW} if sys.platform=='win32' else {}
        child=subprocess.Popen([sys.executable,'-m','biasformer.demo_server','--bundle',str(bundle)],
                               cwd=ROOT,stdout=log,stderr=log,**options)
        try:
            print('Loading trained BiasFormer. The browser will open when it is ready.',flush=True)
            for _ in range(90):
                if child.poll() is not None:raise RuntimeError(f'Server exited. See {log_path}')
                if ready(expected):break
                time.sleep(1)
            else:raise RuntimeError(f'Server did not become ready. See {log_path}')
            webbrowser.open(URL)
            print(f'BiasFormer is ready at {URL}\nKeep this window open. Press Ctrl+C here to stop the demo.',flush=True)
            child.wait()
        except KeyboardInterrupt:
            print('\nStopping BiasFormer.')
        except Exception as exc:
            print(str(exc));return 1
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.kill()
    return 0


if __name__=='__main__':raise SystemExit(main())
