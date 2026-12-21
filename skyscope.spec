# Run this spec on Windows with the matching Python 3.11 x64 environment.
from importlib.util import find_spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH)
SRC = ROOT / "src"

qt_datas, qt_binaries, qt_hidden = collect_all("PySide6")
app_datas = [
    (str(SRC / "skyscope" / "gui" / "theme.qss"), "skyscope/gui"),
]
app_datas += collect_data_files("astropy", include_py_files=False)
cuda_datas, cuda_binaries, cuda_hidden = ([], [], [])
if find_spec("cupy") is not None:
    for package in ("cupy", "cuda", "nvidia", "nvmath"):
        if find_spec(package) is not None:
            package_datas, package_binaries, package_hidden = collect_all(package)
            cuda_datas += package_datas
            cuda_binaries += package_binaries
            cuda_hidden += package_hidden
hiddenimports = qt_hidden + cuda_hidden + collect_submodules("astropy.io.fits") + ["tifffile"]

analysis = Analysis(
    [str(SRC / "skyscope" / "__main__.py")],
    pathex=[str(SRC)],
    binaries=qt_binaries + cuda_binaries,
    datas=qt_datas + app_datas + cuda_datas,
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
