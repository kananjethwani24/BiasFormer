"""Offline contracts for the final trained-model demo and cached CPU trainer."""
import copy
import json
from http.server import ThreadingHTTPServer
import threading
import urllib.error
import urllib.request
import pytest
import torch
from biasformer.joint_smoke import tiny_model,fixture_parts
from biasformer.joint_model import save_model,load_model
from biasformer.joint_training import sha256,predict_rows
from biasformer.joint_data import JointCollator
from biasformer.cached_training import encode_rows,records_from_features,train_cached
from biasformer.demo_server import DemoModel,make_handler


@pytest.fixture
def bundle(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(42)
    tok,model=tiny_model(tmp_path/'base')
    model.trained_tasks=['choice','reward','bias:overconfidence','intensity:overconfidence']
    directory=tmp_path/'demo';directory.mkdir()
    save_model(model,tok,directory/'model',{'status':'SYNTHETIC TEST FIXTURE'})
    parts,_=fixture_parts()
    examples=[dict(id='choice',title='Test choice',subtitle='Synthetic',kind='choice',source='TEST ONLY',example=parts['test'][1]),
              dict(id='bias',title='Test assessment',subtitle='Synthetic',kind='assessment',assessment_bias='overconfidence',source='TEST ONLY',example=parts['test'][-1])]
    (directory/'examples.json').write_text(json.dumps(examples),encoding='utf-8')
    (directory/'results.json').write_text('{}',encoding='utf-8')
    (directory/'demo.json').write_text(json.dumps(dict(checkpoint_sha256=sha256(directory/'model/joint.pt'),
        examples_sha256=sha256(directory/'examples.json'),results_sha256=sha256(directory/'results.json'),
        training={'status':'SYNTHETIC'},dataset={},verification={})),encoding='utf-8')
    return directory


def test_demo_predictions_exclude_current_targets_and_scope_bias_outputs(bundle):
    app=DemoModel(bundle)
    first=app.predict('choice')
    assert sum(x['probability'] for x in first['choice'])==pytest.approx(1)
    app.lookup['choice']['example']['choice']=1-app.lookup['choice']['example']['choice']
    app.lookup['choice']['example']['reward']=999
    app.cache.clear()
    second=app.predict('choice')
    assert first['choice']==second['choice']
    assert first['expected_reward']==second['expected_reward']
    assert first['observed_choice']!=second['observed_choice']
    masked=app.predict('choice',True)
    assert masked['masked']
    assessment=app.predict('bias')
    assert [r['available'] for r in assessment['bias']]==[False,False,False,True]
    assert assessment['choice']==[] and assessment['expected_reward'] is None
    with pytest.raises(ValueError):app.predict('bias',True)


def test_demo_http_readiness_validation_and_static_routes(bundle):
    app=DemoModel(bundle)
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(app))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f'http://127.0.0.1:{server.server_port}'
    try:
        with urllib.request.urlopen(url+'/api/status') as response:assert json.load(response)['ready']
        with urllib.request.urlopen(url+'/') as response:assert b'BiasFormer' in response.read()
        request=urllib.request.Request(url+'/api/predict',data=json.dumps({'id':'choice'}).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request) as response:assert json.load(response)['choice']
        request=urllib.request.Request(url+'/api/predict',data=json.dumps({'id':'choice','current_answer':'A'}).encode())
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        assert error.value.code==400
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(url+'/../README.md')
        assert error.value.code==404
        request=urllib.request.Request(url+'/api/shutdown',data=json.dumps({'checkpoint':'wrong'}).encode())
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        assert error.value.code==400
    finally:server.shutdown();server.server_close();thread.join()


def test_demo_refuses_tampered_examples(bundle):
    with (bundle/'examples.json').open('a') as stream:stream.write(' ')
    with pytest.raises(ValueError,match='artifact checksum'):
        DemoModel(bundle)


def test_frozen_cache_matches_live_encoder_and_training_reloads(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(42)
    tok,model=tiny_model(tmp_path/'base')
    parts,_=fixture_parts()
    features=encode_rows(model,tok,parts['test'],batch_size=2)
    cached=records_from_features(model,parts['test'],features)
    live=predict_rows(model,tok,parts['test'],2)
    for a,b in zip(cached,live):
        assert a['choice_probabilities']==b['choice_probabilities']
        assert a['bias_probabilities']==pytest.approx(b['bias_probabilities'],abs=1e-6)
    provenance={'sha256':{'train':'a','val':'b','test':'c'},'backbone_sha256':'TEST','status':'SYNTHETIC TEST FIXTURE'}
    directory=tmp_path/'run'
    reports,_=train_cached(model,tok,parts,directory,provenance,epochs=2,patience=2)
    _,loaded,metadata=load_model(directory/'best')
    assert metadata['freeze_encoder'] is True
    assert 'bias:overconfidence' in loaded.trained_tasks
    assert reports['test']['status']=='SYNTHETIC TEST FIXTURE'
    assert all(p.grad is None for p in model.choice_model.backbone.parameters())
