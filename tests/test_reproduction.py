"""Tests for arXiv:2612.39320v1 Eq. (1.21), the original data and the numerical values reported in the preprint."""
import os
import unittest
from pathlib import Path
import numpy as np
from scipy.special import eval_hermite,factorial
from figure3 import fit_curve,model,hermite_degree
from reproduce_figure3 import DEFAULT_DATA,get_bins,matches_paper
from verify_release import verify

DATA=Path(os.environ.get("HPSNN_DATA_DIR",str(DEFAULT_DATA)))

class NumericalTests(unittest.TestCase):
    def test_eq_121(self):
        b=np.linspace(-40,40,100)
        for n in (0,1):
            for ell in (1,2,3):
                k=hermite_degree(n,ell);xi=.081;tau=-7.9
                u=b/np.sqrt(100+xi**-2)
                expected=tau*eval_hermite(k,u)*np.exp(-u*u)/np.sqrt(np.pi*2**k*factorial(k))
                np.testing.assert_allclose(model(b,tau,1/np.sqrt(100+xi**-2),k),expected,atol=1e-12)
    def test_synthetic_fit(self):
        b=np.arange(-14.5,15,1.0)
        for n,ell,tau,xi,a0 in [(0,1,3.7,.131,10),(1,2,-3.7,.0501,12)]:
            y=model(b,tau,xi/np.sqrt(1+(a0*xi)**2),hermite_degree(n,ell))
            fit=fit_curve(b,y,n,ell,a_rep=a0)
            self.assertAlmostEqual(fit["xi"],xi,places=6)
            self.assertAlmostEqual(fit["tau"],tau,places=5)
    def test_both_original_datasets(self):
        for n in (0,1):
            b,y,m,stats=get_bins(DATA,n)
            self.assertEqual(stats["n_selected"],40248)
            self.assertEqual(sum(m),30)
            self.assertEqual(stats["metadata_format"],"legacy_h0" if n==0 else "extended")
            for ell in (1,2,3):
                self.assertTrue(matches_paper(fit_curve(b[m],y[m],n,ell)))
    def test_pdf_points_and_curves(self):
        result=verify(DATA)
        self.assertEqual(len(result),2)
        self.assertLess(max(r["C_error"] for r in result),1e-4)
        self.assertLess(max(r["curve_error"] for r in result),5e-5)
    def test_explicit_folding_changes_amplitude(self):
        for n in (0,1):
            b,y,m,r=get_bins(DATA,n,fold_negative_a=True)
            self.assertEqual(r["n_selected"],80039)
            self.assertGreater(abs(fit_curve(b[m],y[m],n,1)["tau"]),14)
    def test_fixed_edges(self):
        for n in (0,1):
            b,y,m,r=get_bins(DATA,n,binning="fixed")
            np.testing.assert_array_equal(b,np.arange(-49.5,50))
            self.assertEqual(r["bin_width"],1)
            self.assertEqual(sum(m),30)

if __name__=="__main__":
    unittest.main()
