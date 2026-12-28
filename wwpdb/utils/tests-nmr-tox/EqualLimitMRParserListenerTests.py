##
# File: EqualLimitMRParserListenerTests.py
# Date:  28-Dec-2026  M. Yokochi
#
# Updates:
##
"""Test cases for restraints whose lower limit equals the upper limit.

Such a restraint must be kept with a warning, not dropped (DAOTHER-9785, https://github.com/yokochi47/bmrb-extract/issues/137).
"""
import io
import os
import sys
import unittest

# import commonsetup first: it mocks ConfigInfo, which ChemCompUtil reads when it is imported
if __package__ is None or __package__ == "":
    from os import path

    sys.path.append(path.dirname(path.dirname(path.abspath(__file__))))
    from commonsetup import TESTOUTPUT  # noqa: F401 pylint: disable=import-error,unused-import
else:
    from .commonsetup import TESTOUTPUT  # noqa: F401 pylint: disable=relative-beyond-top-level

from wwpdb.utils.nmr.io.CifReader import CifReader
from wwpdb.utils.nmr.mr.AmberMRParserListener import AmberMRParserListener
from wwpdb.utils.nmr.mr.DynamoMRParserListener import DynamoMRParserListener
from wwpdb.utils.nmr.nef.NefTranslator import NefTranslator

HERE = os.path.abspath(os.path.dirname(__file__))
CIF_PATH = os.path.join(os.path.dirname(HERE), "tests-nmr", "mock-data", "2l9r.cif")


class EqualLimitMRParserListenerTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cR = CifReader(False, io.StringIO(), use_cache=False)
        assert cls.cR.parse(CIF_PATH)
        cls.nefT = NefTranslator(False, io.StringIO())

    def __validateDistance(self, lower_limit, upper_limit):
        listener = DynamoMRParserListener(False, io.StringIO(), cR=self.cR, nefT=self.nefT)
        listener.f = []
        return listener.validateDistanceRangeWithIndex(1, 1, 1.0, 1.0, None, lower_limit, upper_limit, False), listener.f

    def test_dynamo_distance_equal_limits(self):
        dstFunc, f = self.__validateDistance(3.0, 3.0)
        self.assertIsNotNone(dstFunc)
        self.assertEqual((dstFunc["lower_limit"], dstFunc["upper_limit"]), ("3.000", "3.000"))
        self.assertEqual(len(f), 1)
        self.assertTrue(f[0].startswith("[Range value warning]"))

    def test_dynamo_distance_reversed_limits(self):
        dstFunc, f = self.__validateDistance(3.5, 3.0)
        self.assertIsNone(dstFunc)
        self.assertTrue(f[0].startswith("[Range value error]"))

    def test_amber_rdc_and_csa_equal_limits(self):
        for lower, upper, method in (("dobsl", "dobsu", "validateRdcRange"), ("cobsl", "cobsu", "validateCsaRange")):
            with self.subTest(method=method):
                listener = AmberMRParserListener(False, io.StringIO(), cR=self.cR, nefT=self.nefT)
                f = listener._AmberMRParserListener__f = []  # pylint: disable=protected-access,attribute-defined-outside-init
                setattr(listener, lower, {1: 5.0})
                setattr(listener, upper, {1: 5.0})
                dstFunc = getattr(listener, method)(1, 1.0)
                self.assertIsNotNone(dstFunc)
                self.assertEqual((dstFunc["lower_limit"], dstFunc["upper_limit"]), ("5.0", "5.0"))
                self.assertEqual(len(f), 1)
                self.assertTrue(f[0].startswith("[Range value warning]"))


if __name__ == "__main__":
    unittest.main()
