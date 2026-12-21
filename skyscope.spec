# Run this spec on Windows with the matching Python 3.11 x64 environment.
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH)
SRC = ROOT / "src"

qt_datas, qt_binaries, qt_hidden = collect_all("PySide6")
app_datas = [
    (str(SRC / "skyscope" / "gui" / "theme.qss"), "skyscope/gui"),
]
app_datas += collect_data_files("astropy", include_py_files=False)
hiddenimports = qt_hidden + collect_submodules("astropy.io.fits") + ["tifffile"]

analysis = Analysis(
    [str(SRC / "skyscope" / "__main__.py")],
    pathex=[str(SRC)],
    binaries=qt_binaries,
    datas=qt_datas + app_datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["PyQt5", "PyQt6", "tkinter"],
    noarchive=False,
    optimize=0,
)
archive = PYZ(analysis.pure)

executable = EXE(
    archive,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="SkyScope",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
