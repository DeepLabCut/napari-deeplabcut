# src/napari_deeplabcut/ui/components/labels.py

from __future__ import annotations

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QCursor
from qtpy.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget


class ClickableLabel(QLabel):
    clicked = Signal(str)

    def __init__(self, text: str = "", color: str = "turquoise", parent=None):
        super().__init__(text, parent)
        self._color = color
        self._hovered = False
        self._pre_hover_style = ""

    @property
    def color(self) -> str:
        return self._color

    @color.setter
    def color(self, color: str) -> None:
        self._color = color
        if self._hovered:
            self._apply_hover_style()

    def _apply_hover_style(self) -> None:
        base = self._pre_hover_style.strip()
        if base and not base.endswith(";"):
            base += ";"
        self.setStyleSheet(f"{base} color: {self._color};")

    def mousePressEvent(self, event):  # type: ignore[override]
        self.clicked.emit(self.text())
        super().mousePressEvent(event)

    def enterEvent(self, event):  # type: ignore[override]
        self._hovered = True
        self.setCursor(QCursor(Qt.PointingHandCursor))
        self._pre_hover_style = self.styleSheet()
        self._apply_hover_style()
        super().enterEvent(event)

    def leaveEvent(self, event):  # type: ignore[override]
        self._hovered = False
        self.unsetCursor()
        self.setStyleSheet(self._pre_hover_style)
        super().leaveEvent(event)


class LabelPair(QWidget):
    def __init__(self, color: str, name: str, parent: QWidget):
        super().__init__(parent)
        self._color = color
        self._part_name = name

        self.color_label = QLabel("", parent=self)
        self.part_label = ClickableLabel(name, color=color, parent=self)

        self.color_label.setToolTip(name)
        self.part_label.setToolTip(name)

        self._format_label(self.color_label, 10, 10)
        self._format_label(self.part_label)

        self.color_label.setStyleSheet(f"background-color: {color};")
        self._build()

    @property
    def color(self) -> str:
        return self._color

    @color.setter
    def color(self, color: str) -> None:
        self._color = color
        self.color_label.setStyleSheet(f"background-color: {color};")
        self.part_label.color = color

    @staticmethod
    def _format_label(label: QLabel, height: int | None = None, width: int | None = None) -> None:
        label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        if height is not None:
            label.setMaximumHeight(height)
        if width is not None:
            label.setMaximumWidth(width)

    def _build(self) -> None:
        layout = QHBoxLayout()
        layout.addWidget(self.color_label, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.part_label, alignment=Qt.AlignmentFlag.AlignLeft)
        self.setLayout(layout)

    @property
    def part_name(self) -> str:
        return self._part_name

    @part_name.setter
    def part_name(self, part_name: str) -> None:
        self._part_name = part_name
        self.part_label.setText(part_name)
        self.part_label.setToolTip(part_name)
        self.color_label.setToolTip(part_name)
