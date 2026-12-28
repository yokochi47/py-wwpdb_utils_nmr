##
# File: LoopSymbolMRParserListenerTests.py
# Date:  28-Dec-2026  M. Yokochi
#
# Updates:
##
"""Test cases for symbols of XPLOR-NIH/CNS atom selections inside FOR/WHILE loops.

A symbol derived from the loop symbol by 'evaluate' statements must advance together with it. If the symbols are combined
independently, one restraint becomes a cross product over all iterations; if a derived symbol is tied to the wrong
iteration, the restraint gets the wrong residues. A WHILE loop must yield a restraint per iteration, not only the first
(DAOTHER-9785).
"""
import contextlib
import io
import os
import re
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
from wwpdb.utils.nmr.mr.BaseStackedMRParserListener import BaseStackedMRParserListener
from wwpdb.utils.nmr.mr.CnsMRReader import CnsMRReader
from wwpdb.utils.nmr.mr.XplorMRReader import XplorMRReader

HERE = os.path.abspath(os.path.dirname(__file__))
CIF_PATH = os.path.join(os.path.dirname(HERE), "tests-nmr", "mock-data", "2l9r.cif")

SEQ_ID_PAT = re.compile(r"'seq_id': (\d+)")

FIRST, LAST = 12, 21
SEQ_IDS = list(range(FIRST, LAST + 1))
FOR_ID = f"for $id in ({' '.join(map(str, SEQ_IDS))}) loop a\n"
END_LOOP = "end loop a\n"


def _noe(resid1, resid2):
    return f" noe\n  assign (resid {resid1} and name CA) (resid {resid2} and name N) 4.0 2.2 1.0\n end\n"


def _dihed(*atoms):
    sel = " ".join(f"(resid {resid} and name {name})" for resid, name in atoms)
    return f" restraints dihedral\n  assign {sel} 1.0 -60.0 20.0 2\n end\n"


def _while(symbol, begin, op, end, body, label="a"):
    return f"evaluate (${symbol} = {begin})\nwhile (${symbol} {op} {end}) loop {label}\n{body}end loop {label}\n"


class LoopSymbolMRParserListenerTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cR = CifReader(False, io.StringIO(), use_cache=False)
        assert cls.cR.parse(CIF_PATH)

    def setUp(self):
        # the symbol tables are class attributes: do not let a case see the symbols of another
        BaseStackedMRParserListener.evaluate.clear()
        BaseStackedMRParserListener.evaluateFor.clear()
        BaseStackedMRParserListener.evaluateDependency.clear()

    tearDown = setUp

    def __assertPairs(self, mr, expected):
        for reader in (XplorMRReader, CnsMRReader):
            with self.subTest(reader=reader.__name__):
                self.setUp()
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    r = reader(False, io.StringIO(), cR=self.cR)
                    r.setDebugMode(True)
                    listener, _, _ = r.parse(mr, None, isFilePath=False)
                    reasons = listener.getReasonsForReparsing()
                if reasons is not None:  # e.g. the step of a WHILE loop is known after the first pass
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        r = reader(False, io.StringIO(), cR=self.cR, reasons=reasons)
                        r.setDebugMode(True)
                        listener, _, _ = r.parse(mr, None, isFilePath=False)
                pairs = [tuple(map(int, SEQ_ID_PAT.findall(line))) for line in out.getvalue().splitlines() if "atom1=" in line]
                self.assertEqual(sorted(pairs), sorted(expected))
                self.assertFalse([w for w in listener.warningMessage or [] if "is not defined" in w])

    def test_for_loop_symbol(self):
        self.__assertPairs(FOR_ID + _noe("$id", "$id") + END_LOOP, [(i, i) for i in SEQ_IDS])

    def test_symbol_derived_in_loop(self):
        self.__assertPairs(FOR_ID + " evaluate ($next = $id + 1)\n" + _noe("$id", "$next") + END_LOOP,
                           [(i, i + 1) for i in SEQ_IDS])

    def test_symbol_set_before_loop(self):
        self.__assertPairs("evaluate ($k = 15)\n" + FOR_ID + _noe("$id", "$k") + END_LOOP, [(i, 15) for i in SEQ_IDS])

    def test_loop_symbol_is_right_operand(self):
        self.__assertPairs(FOR_ID + " evaluate ($next = 1 + $id)\n"
                           + _dihed(("$id", "N"), ("$id", "CA"), ("$id", "C"), ("$next", "N")) + END_LOOP,
                           [(i, i, i, i + 1) for i in SEQ_IDS])

    def test_only_derived_symbols(self):
        self.__assertPairs(FOR_ID + " evaluate ($prev = $id - 1)\n evaluate ($next = $id + 1)\n"
                           + _dihed(("$prev", "N"), ("$prev", "CA"), ("$next", "CA"), ("$next", "C")) + END_LOOP,
                           [(i - 1, i - 1, i + 1, i + 1) for i in SEQ_IDS])

    def test_chained_symbols(self):
        self.__assertPairs(FOR_ID + " evaluate ($n1 = $id + 1)\n evaluate ($n2 = $n1 + 1)\n"
                           + _dihed(("$id", "CA"), ("$n1", "CA"), ("$n2", "CA"), ("$n2", "C")) + END_LOOP,
                           [(i, i + 1, i + 2, i + 2) for i in SEQ_IDS])

    def test_symbol_updated_from_itself(self):
        self.__assertPairs(FOR_ID + " evaluate ($n = $id + 1)\n evaluate ($n = $n + 1)\n" + _noe("$id", "$n") + END_LOOP,
                           [(i, i + 2) for i in SEQ_IDS])

    def test_symbol_with_varying_offset(self):
        self.__assertPairs("for $id in (6 7 8 9 10) loop a\n evaluate ($n = $id * 2)\n" + _noe("$id", "$n") + END_LOOP,
                           [(i, i * 2) for i in range(6, 11)])

    def test_phi_with_previous_and_next(self):
        self.__assertPairs(FOR_ID + " evaluate ($prev = $id - 1)\n evaluate ($next = $id + 1)\n"
                           + _dihed(("$prev", "C"), ("$id", "N"), ("$id", "CA"), ("$next", "N")) + END_LOOP,
                           [(i - 1, i, i, i + 1) for i in SEQ_IDS])

    def test_nested_for_loops(self):
        self.__assertPairs("for $r in (13 14 15) loop b\nfor $id in (20 21) loop a\n"
                           + _noe("$r", "$id") + END_LOOP + "end loop b\n",
                           [(r, i) for r in (13, 14, 15) for i in (20, 21)])

    def test_nested_for_loops_with_derived_symbols(self):
        self.__assertPairs("for $r in (13 14 15) loop b\nfor $id in (20 21) loop a\n"
                           " evaluate ($q = $r + 1)\n evaluate ($next = $id + 1)\n"
                           + _dihed(("$r", "C"), ("$q", "N"), ("$id", "CA"), ("$next", "N")) + END_LOOP + "end loop b\n",
                           [(r, r + 1, i, i + 1) for r in (13, 14, 15) for i in (20, 21)])

    def test_while_loop_conditions(self):
        up, down = " evaluate ($id = $id + 1)\n", " evaluate ($id = $id - 1)\n"
        for begin, op, end, update, expected in ((12, "<", 15, up, [12, 13, 14]),
                                                 (12, "<=", 15, up, [12, 13, 14, 15]),
                                                 (12, "#", 15, up, [12, 13, 14]),
                                                 (15, ">", 12, down, [13, 14, 15]),
                                                 (15, ">=", 12, down, [12, 13, 14, 15]),
                                                 (15, "#", 12, down, [13, 14, 15]),
                                                 (12, "<=", 12, up, [12]),
                                                 (12, "<", "13 + 2", up, [12, 13, 14])):
            with self.subTest(condition=f"{begin} {op} {end}"):
                self.__assertPairs(_while("id", begin, op, end, _noe("$id", "$id") + update), [(i, i) for i in expected])

    def test_while_loop_step(self):
        self.__assertPairs(_while("id", 12, "<=", 17, _noe("$id", "$id") + " evaluate ($id = $id + 2)\n"),
                           [(i, i) for i in (12, 14, 16)])
        self.__assertPairs(_while("id", 17, ">=", 12, _noe("$id", "$id") + " evaluate ($id = $id - 2)\n"),
                           [(i, i) for i in (17, 15, 13)])

    def test_while_loop_end_symbol(self):
        self.__assertPairs("evaluate ($last = 15)\n"
                           + _while("id", 12, "<=", "$last", _noe("$id", "$id") + " evaluate ($id = $id + 1)\n"),
                           [(i, i) for i in (12, 13, 14, 15)])

    def test_while_loop_derived_symbols(self):
        self.__assertPairs(_while("id", FIRST, "<=", LAST,
                                  " evaluate ($prev = $id - 1)\n evaluate ($next = 1 + $id)\n"
                                  + _dihed(("$prev", "C"), ("$id", "N"), ("$id", "CA"), ("$next", "N"))
                                  + " evaluate ($id = $id + 1)\n"),
                           [(i - 1, i, i, i + 1) for i in SEQ_IDS])

    def test_while_loop_updated_before_use(self):
        self.__assertPairs(_while("id", 12, "<", 15, " evaluate ($prev = $id)\n evaluate ($id = $id + 1)\n"
                                  + _noe("$prev", "$id")), [(12, 13), (13, 14), (14, 15)])

    def test_symbol_after_while_loop(self):
        self.__assertPairs(_while("id", 12, "<", 15, _noe("$id", "$id") + " evaluate ($id = $id + 1)\n") + _noe("$id", 20),
                           [(12, 12), (13, 13), (14, 14), (15, 20)])

    def test_consecutive_loops_with_same_symbol(self):
        loop = _while("id", 12, "<", 14, _noe("$id", "$id") + " evaluate ($id = $id + 1)\n")
        self.__assertPairs(loop + "for $id in (16 17) loop a\n" + _noe("$id", "$id") + END_LOOP + loop.replace("12", "20").
                           replace("14", "22"), [(i, i) for i in (12, 13, 16, 17, 20, 21)])

    def test_consecutive_while_loops_with_different_steps(self):
        self.__assertPairs(_while("id", 12, "<=", 16, _noe("$id", "$id") + " evaluate ($id = $id + 2)\n")
                           + _while("id", 20, "<=", 22, _noe("$id", "$id") + " evaluate ($id = $id + 1)\n"),
                           [(i, i) for i in (12, 14, 16, 20, 21, 22)])

    def test_loop_symbol_as_restraint_value(self):
        mr = _while("id", 12, "<", 15, " evaluate ($dist = $id / 4)\n" + _noe("$id", "$id").replace("4.0", "$dist")
                    + " evaluate ($id = $id + 1)\n")
        for reader in (XplorMRReader, CnsMRReader):
            with self.subTest(reader=reader.__name__):
                self.setUp()
                listener, _, _ = reader(False, io.StringIO(), cR=self.cR).parse(mr, None, isFilePath=False)
                self.assertTrue([w for w in listener.warningMessage if "varies per loop iteration" in w])

    def test_nested_while_loops(self):
        inner = _while("id", 20, "<=", 21, _noe("$r", "$id") + " evaluate ($id = $id + 1)\n")
        for step in (1, 2):
            with self.subTest(step=step):
                self.__assertPairs(_while("r", 13, "<", 16, inner + f" evaluate ($r = $r + {step})\n", "b"),
                                   [(r, i) for r in range(13, 16, step) for i in (20, 21)])

    def test_outer_loop_symbol_after_inner_loop(self):
        self.__assertPairs("for $r in (13 14 15) loop b\nfor $id in (20 21) loop a\n" + _noe("$r", "$id") + END_LOOP
                           + _noe("$r", "$r") + "end loop b\nevaluate ($r = 25)\n" + _noe("$r", "$r"),
                           [(r, i) for r in (13, 14, 15) for i in (20, 21)] + [(r, r) for r in (13, 14, 15, 25)])


if __name__ == "__main__":
    unittest.main()
