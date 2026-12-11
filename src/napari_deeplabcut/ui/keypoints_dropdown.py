"""Keypoint selection dropdowns bound to a ``keypoints.KeypointStore``."""
# src/napari_deeplabcut/ui/keypoints_dropdown.py

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence

from qtpy.QtWidgets import QGroupBox, QVBoxLayout, QWidget

from napari_deeplabcut.core import keypoints
from napari_deeplabcut.ui.components.dropdown import DropdownMenu

logger = logging.getLogger(__name__)


def create_dropdown_menu(store: keypoints.KeypointStore, items: Sequence[str], attr: str) -> DropdownMenu:
    menu = DropdownMenu(items)

    def item_changed(ind: int):
        current_item = menu.itemText(ind)
        if current_item is not None:
            setattr(store, f"current_{attr}", current_item)

    menu.currentIndexChanged.connect(item_changed)
    return menu


class KeypointsDropdownMenu(QWidget):
    """Keypoint selection UI bound to a KeypointStore."""

    def __init__(
        self,
        store: keypoints.KeypointStore,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.store = store
        self.store.layer.events.current_properties.connect(self.update_menus)
        self._locked = False

        self.id2label: dict[str, list[str]] = defaultdict(list)
        self.menus: dict[str, DropdownMenu] = {}
        self._map_individuals_to_bodyparts()
        self._populate_menus()

        layout1 = QVBoxLayout()
        layout1.addStretch(1)
        group_box = QGroupBox("Keypoint selection")
        layout2 = QVBoxLayout()
        for menu in self.menus.values():
            layout2.addWidget(menu)
        group_box.setLayout(layout2)
        layout1.addWidget(group_box)
        self.setLayout(layout1)

    def _get_ids(self) -> list[str]:
        ids = self.store.ids
        return ids if ids else [""]  # single-animal case: fake one id for consistent logic

    def _map_individuals_to_bodyparts(self) -> None:
        self.id2label.clear()  # preserve config order
        for keypoint in self.store._keypoints:
            label = keypoint.label
            id_ = keypoint.id
            if label not in self.id2label[id_]:
                self.id2label[id_].append(label)

    def _populate_menus(self) -> None:
        ids = self._get_ids()
        if not ids:
            return
        id_ = ids[0]
        if id_:
            menu = create_dropdown_menu(self.store, list(self.id2label), "id")
            menu.currentTextChanged.connect(self.refresh_label_menu)
            self.menus["id"] = menu
        self.menus["label"] = create_dropdown_menu(self.store, self.id2label[id_], "label")

    def _update_items(self) -> None:
        ids = self._get_ids()
        if not ids:
            return
        id_ = ids[0]
        if id_:
            self.menus["id"].update_items(list(self.id2label))
        self.menus["label"].update_items(self.id2label[id_])

    def update_menus(self, event=None) -> None:
        keypoint = self.store.current_keypoint
        for attr, menu in self.menus.items():
            val = getattr(keypoint, attr)
            if menu.currentText() != val:
                menu.update_to(val)

    def refresh_label_menu(self, text: str) -> None:
        menu = self.menus["label"]
        menu.blockSignals(True)
        menu.clear()
        menu.blockSignals(False)
        menu.addItems(self.id2label[text])

    def smart_reset(self, event=None) -> None:
        """Set current keypoint to the first unlabeled one."""
        if self._locked:
            return

        # Skip work for explicitly hidden/inactive menus, but do not require the
        # widget to be shown yet: tests and some construction paths invoke this
        # before a top-level show().
        try:
            if self.isHidden():
                return
        except RuntimeError:
            return

        keypoints_ = getattr(self.store, "_keypoints", None) or []
        if not keypoints_:
            return

        unannotated = ""
        already_annotated = self.store.annotated_keypoints
        for keypoint in keypoints_:
            if keypoint not in already_annotated:
                unannotated = keypoint
                break

        target = unannotated if unannotated else keypoints_[0]

        # Avoid redundant setter/event churn on every frame step.
        if self.store.current_keypoint != target:
            self.store.current_keypoint = target
