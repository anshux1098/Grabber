# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['C:\\grabber\\person-finder\\desktop.py'],
    pathex=[],
    binaries=[],
    datas=[('C:\\grabber\\person-finder\\frontend\\dist', 'frontend\\dist')],
    hiddenimports=['watchdog', 'watchdog.observers', 'watchdog.events', 'webview', 'pythonnet', 'clr_loader', 'gallery'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Gallery',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='Gallery',
)
