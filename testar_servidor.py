"""Testes HTTP: catálogo sem resultados e validação de entradas."""
import json
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch
from http.server import ThreadingHTTPServer
import servidor

class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), servidor.Handler)
        cls.url = 'http://127.0.0.1:' + str(cls.server.server_port)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close()
    def post(self, payload, status, origin=None):
        headers={'Content-Type':'application/json'}
        if origin: headers['Origin']=origin
        req=Request(self.url+'/api/analyze', data=json.dumps(payload).encode(), headers=headers)
        try: response=urlopen(req)
        except HTTPError as exc: response=exc
        with response:
            self.assertEqual(response.status,status)
            return json.load(response)
    def test_catalog_no_saved_results(self):
        with urlopen(self.url+'/api/catalog') as response: data=json.load(response)
        self.assertEqual(len(data['solos']),6)
        self.assertGreaterEqual(len(data['misturas']),2)
        controlados=[x for x in data['misturas'] if x.get('tipo','controlado')=='controlado']
        self.assertEqual(len(controlados),2)
        self.assertTrue(all(x.get('fonte') for x in data['misturas'] if x.get('tipo')=='real'))
        self.assertTrue(all('eventos' not in x and 'faixas' not in x for group in data.values() for x in group))
    def test_path_rejected(self):
        self.post({'action':'identify','ids':['../identificacao.py']},400)
    def test_wrong_kind(self):
        self.post({'action':'separate','ids':['solo0']},400)
    def test_cross_origin(self):
        self.post({'action':'identify','ids':['solo0']},403,'https://example.com')
    def test_job_dispatched_and_busy(self):
        with patch.object(servidor.POOL,'submit') as submit:
            result=self.post({'action':'identify','ids':['solo0']},202)
            submit.assert_called_once_with(servidor.process,result['id'],['solo0'],'identify')
            self.post({'action':'identify','ids':['solo0']},409)
            with servidor.LOCK: servidor.JOBS.clear()

if __name__=='__main__': unittest.main()
