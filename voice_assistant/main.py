"""Start the desktop assistant's speech transcription test page."""

import sys

from PySide6.QtWidgets import QApplication

from voice_assistant.ui.side_panel import SpeechTestPage


def main() -> int:
    app = QApplication(sys.argv)
    page = SpeechTestPage()
    page.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())