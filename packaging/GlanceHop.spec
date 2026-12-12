# PyInstaller spec for GlanceHop.app. Build with packaging/build_dmg.sh.
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = SPECPATH + "/.."
VERSION = "0.1.0"

a = Analysis(
    [SPECPATH + "/glancehop_app.py"],
    pathex=[ROOT],
    datas=collect_data_files("mediapipe") + [(SPECPATH + "/build/models", "models")],
    binaries=collect_dynamic_libs("mediapipe"),
    hiddenimports=["pynput.keyboard._darwin", "pynput.mouse._darwin", "mediapipe.tasks.python.vision"],
    excludes=["matplotlib", "tkinter", "pytest", "IPython"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="GlanceHop", console=False, target_arch="arm64")
coll = COLLECT(exe, a.binaries, a.datas, name="GlanceHop")
app = BUNDLE(
    coll,
    name="GlanceHop.app",
    bundle_identifier="io.github.aditya1910.glancehop",
    version=VERSION,
    info_plist={
        "CFBundleShortVersionString": VERSION,
        "LSUIElement": True,
        "LSMinimumSystemVersion": "13.0",
        "NSCameraUsageDescription": "GlanceHop uses the camera to see which screen you look at. Images stay on this Mac.",
        "NSHighResolutionCapable": True,
    },
)
