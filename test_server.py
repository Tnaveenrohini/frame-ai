from fastapi.testclient import TestClient
from PIL import Image
import base64,io
import server
from unittest.mock import patch
client=TestClient(server.app)
payload={'mode':'text','prompt':'mountain','style':'Cinematic','aspect_ratio':'1:1','model':'sd15','reference_image':None}
def test_home(): assert client.get('/').status_code==200
def test_health(): assert client.get('/health').json()['version']=='0.3'
def test_valid():
    with patch.object(server.engine,'generate',return_value=(Image.new('RGB',(32,32)),42)) as f:
        r=client.post('/generate',json=payload); assert r.status_code==200 and r.json()['seed']==42
        assert r.json()['image_url'].startswith('data:image/png;base64,');f.assert_called_once()
def test_reference():
    b=io.BytesIO();Image.new('RGB',(32,32)).save(b,format='PNG')
    with patch.object(server.engine,'generate',return_value=(Image.new('RGB',(32,32)),42)) as f:
        r=client.post('/generate',json=dict(payload,mode='reference',reference_image='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()));assert r.status_code==200;assert f.call_args.args[3].size==(32,32)
def test_invalid():
    assert client.post('/generate',json=dict(payload,prompt=' ')).status_code==422
    assert client.post('/generate',json=dict(payload,mode='reference',reference_image='bad')).status_code==400
    assert client.post('/generate',json=payload,headers={'Origin':'https://evil.example'}).status_code==403
def test_busy():
    with server.lock: assert client.post('/generate',json=payload).status_code==429
def test_blocked():
    with patch.object(server.engine,'generate',side_effect=server.BlockedImage):assert client.post('/generate',json=payload).status_code==422

video={'mode':'text','prompt':'mountain','camera':'Static','duration':3,'aspect_ratio':'16:9','model':'ltx-video','reference_image':None}
def test_video_text():
    with patch.object(server.VideoEngine,'generate',return_value=(b'fake-test-mp4',123)) as f:
        r=client.post('/generate-video',json=video); assert r.status_code==200 and r.json()['seed']==123
        assert r.json()['video_url'].startswith('data:video/mp4;base64,'); f.assert_called_once()
def test_video_reference():
    b=io.BytesIO(); Image.new('RGB',(32,32)).save(b,format='PNG')
    with patch.object(server.VideoEngine,'generate',return_value=(b'test',123)) as f:
        r=client.post('/generate-video',json=dict(video,mode='reference',reference_image='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()));assert r.status_code==200;assert f.call_args.args[4].size==(32,32)
def test_video_validation():
    assert client.post('/generate-video',json=dict(video,duration=99)).status_code==422
    assert client.post('/generate-video',json=dict(video,mode='reference')).status_code==400
    assert client.post('/generate-video',json=video,headers={'Origin':'https://evil.example'}).status_code==403
def test_video_busy():
    with server.lock: assert client.post('/generate-video',json=video).status_code==429
def test_video_blocked():
    with patch.object(server.VideoEngine,'generate',side_effect=server.BlockedImage): assert client.post('/generate-video',json=video).status_code==422
