"""
Entry point — SONIK QA Vision Tool

Behaviour:
    Starts the PyQt5 desktop app (AppWindow), or runs the SharePoint report
    upload when called as `python app/app.py --upload-report ...`.
Implementation:
    sys.argv[1:2] == ["--upload-report"] -> SystemExit(graph.upload_report.main(argv[2:]));
    otherwise QApplication(sys.argv) -> AppWindow().show() -> app.exec_().
    Packaged with PyInstaller (app.spec: Analysis(['app/app.py'],
    pathex=['app']); README: pyinstaller --onefile --paths=app app/app.py).
References:
    - PyInstaller usage: https://pyinstaller.org/en/stable/usage.html
See: docs/SONIK QA Vision tool -codebase.md §0.2, 16
"""

import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ["--upload-report"]:
        from graph.upload_report import main

        raise SystemExit(main(sys.argv[2:]))

    from PyQt5.QtWidgets import QApplication
    from windows.app_window import AppWindow

    app = QApplication(sys.argv)
    window = AppWindow()
    window.show()
    sys.exit(app.exec_())
