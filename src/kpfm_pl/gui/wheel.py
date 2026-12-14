"""Keep the mouse wheel from changing fields by accident.

The control columns are long and scrolled with the mouse wheel. By default a
spin box or drop-down that passes under the pointer while scrolling grabs the
wheel and changes its value. :class:`WheelGuard` (an application-wide event
filter, installed by the main window) only lets the wheel change a field after
it was clicked, i.e. while it has the keyboard focus. Otherwise the wheel
event goes on to the parent, so the control column keeps scrolling.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox

__all__ = ["WheelGuard", "install_wheel_guard"]

#: Widgets whose value the wheel would change.
_GUARDED = (QAbstractSpinBox, QComboBox)


class WheelGuard(QObject):
    """Event filter: the wheel only changes a focused spin box or drop-down."""

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt name)
        kind = event.type()
        if kind == QEvent.Type.Polish and isinstance(obj, _GUARDED):
            # The default focus policy (WheelFocus) would hand the focus to a
            # field as soon as the wheel touches it; a click or Tab is needed now.
            if obj.focusPolicy() == Qt.FocusPolicy.WheelFocus:
                obj.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        elif kind == QEvent.Type.Wheel and isinstance(obj, _GUARDED) and not obj.hasFocus():
            # Ignored and filtered: Qt passes the wheel on to the parent widgets
            # (the scroll area of the control column).
            event.ignore()
            return True
        return False


def install_wheel_guard(app: QApplication | None = None) -> WheelGuard:
    """Install one :class:`WheelGuard` on ``app`` (the running application).

    Calling it again returns the guard that is already installed. Install it
    before the widgets are shown, so their focus policy is adjusted.
    """
    app = app or QApplication.instance()
    guard = app.findChild(WheelGuard)
    if guard is None:
        guard = WheelGuard(app)
        app.installEventFilter(guard)
    return guard
