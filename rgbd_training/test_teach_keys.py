"""Offscreen dialog tests. No ROS graph, camera, robot or motion launcher."""
import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5 import QtCore as C, QtGui as G, QtTest as T, QtWidgets as W

from teach_keys import TeachKeys


def prompt(stage='ready', **kw):
    req = dict(event='teach', token='a' * 32, signature='CENTER 4 TEST Z150', stage=stage,
               tcp_mm=[12, -44, 200.0], bottom_mm=[12, -44, 150],
               goal_mm=None if stage == 'ready' else [17, -44, 200.0],
               camera=False, station=False, notice='실험')
    return dict(req, **kw)


class Keyboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication(['keyboard_test'])

    def setUp(self):
        self.host = W.QWidget()
        self.host.show()
        self.addCleanup(self.host.close)
        self.sent = []
        self.win = TeachKeys(self.host, self.sent.append, lambda: self.sent.append('cancel'))
        self.addCleanup(self.win.shutdown)
        self.win.show()
        self.app.processEvents()
        self.assertTrue(self.win.hasFocus())
        self.assertTrue(self.win.isActiveWindow())

    def click(self, key, mods=C.Qt.NoModifier):
        T.QTest.keyClick(self.win, key, mods)

    def test_review(self):
        self.click(C.Qt.Key_Left)
        self.win.offer(prompt())
        self.click(C.Qt.Key_Return)
        self.click(C.Qt.Key_Right)
        self.click(C.Qt.Key_Down)
        self.click(C.Qt.Key_Return)
        self.assertEqual(self.sent, ['x+5'])
        self.win.offer(prompt('preview'))
        self.assertEqual(self.win.rows[2][0].text(), '+17.00')
        self.assertEqual(self.win.rows[1][2].text(), '+150.00')
        for key in (C.Qt.Key_C, C.Qt.Key_T, C.Qt.Key_F, C.Qt.Key_Down, C.Qt.Key_1, C.Qt.Key_Space):
            self.click(key)
        self.click(C.Qt.Key_Return)
        self.click(C.Qt.Key_Return)
        self.assertEqual(self.sent, ['x+5', 'confirm'])
        self.win.offer(prompt())
        self.assertEqual(self.win.rows[2][0].text(), '—')
        self.click(C.Qt.Key_Left)
        self.win.offer(prompt('preview'))
        self.click(C.Qt.Key_Backspace)
        self.assertEqual(self.sent, ['x+5', 'confirm', 'x-5', 'skip'])

    def test_step_size(self):
        for step, direction in [(1, C.Qt.Key_Down), (3, C.Qt.Key_Up), (2, C.Qt.Key_Left)]:
            self.win.offer(prompt())
            self.click(C.Qt.Key_0 + step)
            self.click(direction)
        self.assertEqual(self.sent, ['y-1', 'y+10', 'x-5'])

    def test_save_and_finish(self):
        self.win.offer(prompt())
        self.click(C.Qt.Key_F)
        self.click(C.Qt.Key_C)
        self.click(C.Qt.Key_T)
        self.win.offer(prompt(camera=True))
        self.click(C.Qt.Key_T)
        self.win.offer(prompt(camera=True, station=True))
        self.click(C.Qt.Key_F)
        self.assertEqual(self.sent, ['camera', 'station', 'finish'])

    def test_finish_one_point_embedded(self):
        self.win.shutdown()
        self.host.show()
        self.host.activateWindow()
        for key in ('camera', 'station'):
            editor = TeachKeys(self.host, self.sent.append, self.fail, embedded=True)
            self.assertFalse(editor.isWindow())
            editor.show()
            editor.setFocus()
            self.app.processEvents()
            editor.offer(prompt(**{key: True}))
            T.QTest.keyClick(editor, C.Qt.Key_F)
            editor.shutdown()
        self.assertEqual(self.sent, ['finish','finish'])

    def test_held_and_modified_keys(self):
        self.win.offer(prompt())
        self.click(C.Qt.Key_Left, C.Qt.ShiftModifier)
        self.click(C.Qt.Key_T, C.Qt.ControlModifier)
        T.QTest.keyPress(self.win, C.Qt.Key_Right)
        self.win.offer(prompt('preview'))
        self.click(C.Qt.Key_Return)
        T.QTest.keyRelease(self.win, C.Qt.Key_Right)
        self.click(C.Qt.Key_Return, C.Qt.AltModifier)
        for kind in (C.QEvent.KeyPress, C.QEvent.KeyRelease):
            self.app.sendEvent(self.win, G.QKeyEvent(kind, C.Qt.Key_Return, C.Qt.NoModifier, '', True))
        self.assertEqual(self.sent, ['x+5'])
        self.click(C.Qt.Key_Return)
        self.assertEqual(self.sent, ['x+5', 'confirm'])

    def test_click_only_embedded(self):
        self.win.shutdown()
        self.host.activateWindow()
        editor = TeachKeys(self.host, self.sent.append, self.fail, embedded=True)
        self.addCleanup(editor.shutdown)
        editor.show()
        self.app.processEvents()
        editor.offer(prompt())
        self.assertLessEqual(editor.minimumSizeHint().height(), 400)
        editor.controls['finish'].click()
        editor.controls['confirm'].click()
        self.assertEqual(self.sent, [])
        editor.sizes[10].click()
        editor.controls['x-'].click()
        editor.controls['x-'].click()
        editor.offer(prompt('preview'))
        editor.controls['camera'].click()
        editor.controls['skip'].click()
        editor.offer(prompt())
        editor.controls['y+'].click()
        editor.offer(prompt('preview'))
        editor.controls['confirm'].click()
        editor.offer(prompt())
        editor.controls['station'].click()
        editor.offer(prompt(station=True))
        editor.controls['finish'].click()
        self.assertEqual(self.sent, ['x-10','skip','y+10','confirm','station','finish'])

    def test_inactive_focus(self):
        self.win.offer(prompt('preview'))
        self.win.clearFocus()
        self.click(C.Qt.Key_Return)
        self.assertEqual(self.sent, [])
        self.win.setFocus()
        self.click(C.Qt.Key_Return)
        self.assertEqual(self.sent, ['confirm'])

    def test_cancel_once_while_busy(self):
        self.win.offer(prompt())
        self.click(C.Qt.Key_Right)
        self.click(C.Qt.Key_Escape)
        self.win.close()
        self.win.offer(prompt('preview'))
        self.click(C.Qt.Key_Return)
        self.assertEqual(self.sent, ['x+5', 'cancel'])

    def test_no_default_or_implicit_cancel(self):
        self.assertFalse(self.win.stop.isDefault())
        self.assertFalse(self.win.stop.autoDefault())
        self.win.shutdown()
        self.assertFalse(self.win.isVisible())
        self.assertEqual(self.sent, [])

    def test_stop_or_close(self):
        self.win.offer(prompt('preview'))
        self.win.stop.click()
        self.assertEqual(self.sent, ['cancel'])
        self.assertTrue(self.win.isVisible())

    def test_close_requests_cancellation(self):
        self.win.close()
        self.assertEqual(self.sent, ['cancel'])

    def test_invalid_prompt(self):
        for req in (prompt('preview', goal_mm=None), prompt('preview', goal_mm=[1, 2, float('nan')]),
                    prompt(camera=1), prompt('invalid'), prompt(tcp_mm=[1, 2])):
            with self.assertRaises(ValueError):
                self.win.offer(req)
        self.win.offer(prompt())
        with self.assertRaises(ValueError):
            self.win.offer(prompt('preview'))
        self.assertEqual(self.sent, [])


if __name__ == '__main__':
    unittest.main()
