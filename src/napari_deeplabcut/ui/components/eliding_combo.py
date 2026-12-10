from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtWidgets import QComboBox, QStyle, QStyleOptionComboBox, QStylePainter


class _ElidingComboPainter(QObject):
    """Paints a combo box's current text elided to the width of its edit field."""

    def __init__(self, combo: QComboBox, mode: Qt.TextElideMode):
        super().__init__(combo)
        self._combo = combo
        self._mode = mode

    def elided_text(self) -> str:
        option = QStyleOptionComboBox()
        self._combo.initStyleOption(option)
        field = self._combo.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, self._combo)
        return self._combo.fontMetrics().elidedText(option.currentText, self._mode, field.width())

    def eventFilter(self, obj, event) -> bool:
        if obj is not self._combo:
            return False
        if event.type() == QEvent.ToolTip:
            self._combo.setToolTip(self._combo.currentText())
            return False
        if event.type() != QEvent.Paint:
            return False
        painter = QStylePainter(self._combo)
        option = QStyleOptionComboBox()
        self._combo.initStyleOption(option)
        painter.drawComplexControl(QStyle.CC_ComboBox, option)
        option.currentText = self.elided_text()
        painter.drawControl(QStyle.CE_ComboBoxLabel, option)
        return True


def make_elide_combobox(combo: QComboBox, *, mode: Qt.TextElideMode = Qt.ElideLeft, min_chars: int = 12) -> QComboBox:
    """Stop ``combo`` from widening to its longest item; elide its text and show it in full on hover."""
    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(min_chars)
    combo.installEventFilter(_ElidingComboPainter(combo, mode))
    return combo
