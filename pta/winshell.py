"""
Windows taskbar identity: PTA's icon in the taskbar, also when pinned.

The app runs inside pythonw.exe, so on its own Windows shows Python's (or a blank) icon, and a pin
made from the running window starts pythonw.exe with no arguments. Three things fix it:
  - an AppUserModelID for the process (pta.ui.main sets it),
  - the same ID + relaunch command + icon on the window (set_window),
  - the same ID on the shortcuts (python -m pta.winshell shortcut <file.lnk>), so the shortcut, the
    running window and a pin are one taskbar button with the PTA icon.
Needs pywin32; without it nothing happens (the app works the same).
"""

import os
import sys

APP_ID = "PlateToAOVs.PTA"
HERE = os.path.dirname(os.path.abspath(__file__))
ICON = os.path.join(HERE, "assets", "pta_icon.ico")


def _launcher():
    """the command a pinned button runs: pythonw.exe -m pta, in the app's folder"""
    d, b = os.path.split(sys.executable)
    exe = os.path.join(d, "pythonw.exe") if os.path.isfile(os.path.join(d, "pythonw.exe")) else sys.executable
    return '"%s" -m pta' % exe


def set_window(hwnd):
    if sys.platform != "win32":
        return False
    try:
        from win32com.propsys import propsys, pscon
        import pythoncom
        store = propsys.SHGetPropertyStoreForWindow(int(hwnd), propsys.IID_IPropertyStore)
        for key, value in ((pscon.PKEY_AppUserModel_ID, APP_ID),
                           (pscon.PKEY_AppUserModel_RelaunchCommand, _launcher()),
                           (pscon.PKEY_AppUserModel_RelaunchDisplayNameResource, "PlateToAOVs"),
                           (pscon.PKEY_AppUserModel_RelaunchIconResource, ICON + ",0")):
            store.SetValue(key, propsys.PROPVARIANTType(value, pythoncom.VT_LPWSTR))
        store.Commit()
        return True
    except Exception:
        return False


def set_shortcut(lnk):
    from win32com.propsys import propsys, pscon
    import pythoncom
    store = propsys.SHGetPropertyStoreFromParsingName(os.path.abspath(lnk), None, 2, propsys.IID_IPropertyStore)
    store.SetValue(pscon.PKEY_AppUserModel_ID, propsys.PROPVARIANTType(APP_ID, pythoncom.VT_LPWSTR))
    store.Commit()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "shortcut":
        for p in sys.argv[2:]:
            try:
                set_shortcut(p)
            except Exception as e:
                print("  taskbar id not set on %s: %s" % (p, e))
