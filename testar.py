import unittest
import numpy as np
from identificacao import detectar_ataques, FS
from ritmo import compare

class Testes(unittest.TestCase):
    def test_silencio(self):
        for m in ['fluxo','energia']:self.assertEqual(len(detectar_ataques(np.zeros(FS),m)),0)
    def test_trecho_curto(self):self.assertEqual(len(detectar_ataques(np.zeros(10))),0)
    def test_nan(self):
        with self.assertRaises(ValueError):detectar_ataques(np.array([np.nan]*FS))
    def test_sequencia_correta(self):self.assertTrue(compare([0,.5,1],[2,2.5,3])['recognized'])
    def test_falta(self):self.assertFalse(compare([0,.5,1],[0,1])['recognized'])
    def test_extra(self):self.assertFalse(compare([0,.5,1],[0,.25,.5,1])['recognized'])
    def test_atraso(self):self.assertFalse(compare([0,.5,1],[0,.65,1])['recognized'])
    def test_parcial(self):self.assertFalse(compare([0,.5,1],[0,.5])['recognized'])
    def test_andamento(self):self.assertFalse(compare([0,.5,1],[0,.8,1.6])['recognized'])

if __name__=='__main__':unittest.main(verbosity=2)
