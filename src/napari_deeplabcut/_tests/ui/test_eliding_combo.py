from qtpy.QtCore import QEvent, QPoint
from qtpy.QtGui import QHelpEvent
from qtpy.QtWidgets import QApplication, QComboBox

from napari_deeplabcut.ui.components.eliding_combo import _ElidingComboPainter, make_elide_combobox

LONG = r"C:\Users\someone\Videos\experiments\2026-12-01_mouse_reaching_session_04_camera_left.mp4"


def _combo(qtbot, *items):
    combo = QComboBox()
    qtbot.addWidget(combo)
    combo.addItems(items)
    return combo


def hover_tooltip(combo: QComboBox) -> str:
    QApplication.sendEvent(combo, QHelpEvent(QEvent.ToolTip, QPoint(1, 1), combo.mapToGlobal(QPoint(1, 1))))
    return combo.toolTip()


def test_elide_combo_caps_minimum_width(qtbot):
    plain = _combo(qtbot, LONG)
    elided = make_elide_combobox(_combo(qtbot, LONG))

    assert elided.minimumSizeHint().width() < plain.minimumSizeHint().width() / 2


def test_elide_combo_keeps_end_of_text_when_narrow(qtbot):
    combo = make_elide_combobox(_combo(qtbot, LONG))
    combo.resize(200, combo.sizeHint().height())

    text = combo.findChild(_ElidingComboPainter).elided_text()

    assert text.startswith("…")
    assert LONG.endswith(text[1:])
    assert combo.currentText() == LONG


def test_elide_combo_tooltip_follows_current_text(qtbot):
    combo = make_elide_combobox(_combo(qtbot, LONG, "short"))
    assert hover_tooltip(combo) == LONG

    combo.setCurrentIndex(1)
    assert hover_tooltip(combo) == "short"

    combo.setItemText(1, "renamed")
    assert hover_tooltip(combo) == "renamed"


def test_elide_combo_paints_without_error(qtbot):
    combo = make_elide_combobox(_combo(qtbot, LONG))
    combo.resize(200, combo.sizeHint().height())

    assert not combo.grab().isNull()
