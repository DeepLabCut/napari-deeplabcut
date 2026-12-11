import os

from dlccore.config import ProjectConfig
from qtpy.QtCore import QSettings, Qt

from .utils import _get_int_env

# Colormap settings
DEFAULT_SINGLE_ANIMAL_CMAP: str = ProjectConfig.model_fields["colormap"].default
DEFAULT_MULTI_ANIMAL_INDIVIDUAL_CMAP = "Set3"
DEFAULT_PCUTOFF: float = ProjectConfig.model_fields["pcutoff"].default

# UI settings
_OVERWRITE_CONFIRM_ENABLED_KEY = "napari_deeplabcut/overwrite/confirm_enabled"
AUTO_OPEN_KEYPOINT_CONTROLS_KEY = "napari_deeplabcut/ui/auto_open_keypoint_controls"
## Shortcuts
### By default, dropdown menus in Qt will jump to any item that starts with the key pressed.
### so that pressing "s" will jump to e.g. "snout" if it is the first item starting with "s".
### Since this conflicts with the "w" and "s" shortcuts for seeking frames, we ignore these keys for dropdown menus.
IGNORED_FOR_DROPDOWN_MENU_SEEKING_KEYS = {Qt.Key_W, Qt.Key_S}
## Trajectory plot
_MIN_TRAJ_PLOT_WINDOW = 1
_DEFAULT_TRAJ_PLOT_WINDOW = 50

# Tracking settings
TRACKING_SHORTCUTS_ENABLED = os.environ.get("NAPARI_DLC_TRACKING_SHORTCUTS_ENABLED", "1") == "1"

# Reader settings
VIDEO_READER_MIN_CHUNK_SIZE = _get_int_env(
    "NAPARI_DLC_VIDEO_READER_MIN_CHUNK_SIZE", 8, minimum=1
)  # lower if you have very little RAM
VIDEO_READER_CHUNK_TARGET_MB = _get_int_env(
    "NAPARI_DLC_VIDEO_READER_CHUNK_TARGET_MB", 256, minimum=1
)  # lower if you have very little RAM


def get_overwrite_confirmation_enabled() -> bool:
    """Return whether overwrite confirmation dialogs are enabled."""
    settings = QSettings()
    return settings.value(_OVERWRITE_CONFIRM_ENABLED_KEY, True, type=bool)


def set_overwrite_confirmation_enabled(enabled: bool) -> None:
    """Persist whether overwrite confirmation dialogs are enabled."""
    settings = QSettings()
    settings.setValue(_OVERWRITE_CONFIRM_ENABLED_KEY, bool(enabled))


def get_auto_open_keypoint_controls() -> bool:
    """Return whether keypoint controls should be auto-opened."""
    settings = QSettings()
    return settings.value(AUTO_OPEN_KEYPOINT_CONTROLS_KEY, True, type=bool)


def set_auto_open_keypoint_controls(enabled: bool) -> None:
    """Persist whether keypoint controls should be auto-opened."""
    settings = QSettings()
    settings.setValue(AUTO_OPEN_KEYPOINT_CONTROLS_KEY, bool(enabled))
