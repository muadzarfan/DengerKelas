"""Expected failures through the real FastAPI WebSocket interface."""
import os
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from docx import Document
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from app.main import create_app
from src.streaming.config import Settings
from src.streaming.runtime import LocalWhisper


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ,{"DENGERKELAS_MODEL_PATH":"data/checkpoints/deliberately-missing"}):
            cls.app=create_app()

    def test_missing_model_keeps_interface_available(self):
        with TestClient(self.app) as client:
            self.assertFalse(client.get('/step2/health').json()['model_ready'])
            self.assertEqual(client.get('/').status_code,200)
            with client.websocket_connect('/step2/audio') as ws:
                ws.send_json({'type':'start','sample_rate':48000})
                self.assertIn('Model lokal belum siap',ws.receive_json()['error'])

    def test_website_routes_and_word_export(self):
        with TestClient(self.app) as client:
            for path in ('/', '/dengarkan', '/hasil'):
                self.assertEqual(client.get(path).status_code, 200)
            self.assertEqual(client.get('/assets/client.js').status_code, 200)
            self.assertEqual(client.get('/assets/interface.css').status_code, 200)
            text = 'A & B membahas <model>.\nPenjelasan berlanjut.'
            response = client.post('/api/transkrip.docx', json={'text': text})
            self.assertEqual(response.status_code, 200)
            self.assertIn('DengerKelas-Transkrip.docx', response.headers['Content-Disposition'])
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
            document = Document(BytesIO(response.content))
            self.assertEqual([p.text for p in document.paragraphs], ['Transkrip kelas', *text.splitlines()])
            self.assertEqual(client.post('/api/transkrip.docx', json={'text': ' \t '}).status_code, 422)

    def test_microphone_failure_message_and_reset(self):
        with TestClient(self.app) as client:
            with client.websocket_connect('/step2/audio') as ws:
                ws.send_json({'type':'capture_error','message':'simulated permission denial'})
                self.assertIn('mikrofon gagal',ws.receive_json()['error'])
                ws.send_json({'type':'reset'})
                result=ws.receive_json()
                self.assertEqual(result['type'],'reset')
                self.assertEqual(result['history'],'')

    def test_audio_without_start_is_rejected(self):
        with TestClient(self.app) as client:
            with client.websocket_connect('/step2/audio') as ws:
                ws.send_bytes(b'\x00'*400)
                self.assertIn('Start a session',ws.receive_json()['error'])

    @patch('src.streaming.runtime.WhisperModel')
    def test_runtime_accepts_both_ctranslate2_vocabulary_formats(self, load_model):
        for vocabulary in ('vocabulary.json', 'vocabulary.txt'):
            with self.subTest(vocabulary=vocabulary), TemporaryDirectory() as directory:
                for name in ('model.bin', 'config.json', 'tokenizer.json', vocabulary):
                    (Path(directory) / name).touch()
                backend = LocalWhisper(Settings(model_path=directory))
                self.assertIs(backend.model, load_model.return_value)

    def test_hosted_socket_accepts_only_configured_https_origin(self):
        origin = 'https://dengerkelas.example.test'
        with patch.dict(os.environ, {'DENGERKELAS_PUBLIC_ORIGIN': origin + ':443/'}), \
             patch('app.main.LocalWhisper'):
            app = create_app()
        with TestClient(app) as client:
            self.assertEqual(client.get('/step2/health').json(), {'model_ready': True})
            for headers in ({}, {'origin': 'https://other.example.test'}, {'origin': 'http://dengerkelas.example.test'}):
                with self.subTest(headers=headers), self.assertRaises(WebSocketDisconnect) as error:
                    with client.websocket_connect('/step2/audio', headers=headers):
                        self.fail('Unexpected WebSocket origin accepted')
                self.assertEqual(error.exception.code, 1008)
            with client.websocket_connect('/step2/audio', headers={'origin': origin}) as socket:
                socket.send_json({'type': 'reset'})
                self.assertEqual(socket.receive_json()['type'], 'reset')


if __name__=='__main__':
    unittest.main(verbosity=2)
