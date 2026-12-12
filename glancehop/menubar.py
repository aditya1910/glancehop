"""GlanceHop menu-bar app (AppKit). The tracking itself runs in `app.Tracker`."""

import os
import subprocess

# OpenCV cannot ask for camera access from a worker thread, so the app asks on the main thread instead.
os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")

import objc  # noqa: E402
from AppKit import (  # noqa: E402
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSImage,
    NSMenu,
    NSMenuItem,
    NSStatusBar,
    NSVariableStatusItemLength,
)
from AVFoundation import AVCaptureDevice, AVMediaTypeVideo  # noqa: E402
from Foundation import NSObject  # noqa: E402
from PyObjCTools import AppHelper  # noqa: E402

from .app import STOPPED, Tracker  # noqa: E402
from .cli import DEFAULT_HOME  # noqa: E402
from .hardware import default_runtime  # noqa: E402

CAMERA_SETTINGS = "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"
AUTHORIZED, NOT_DETERMINED = 3, 0


def _request_accessibility() -> None:
    from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt

    AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})


class MenuController(NSObject):
    def init(self):
        self = objc.super(MenuController, self).init()
        self.tracker = Tracker(default_runtime, DEFAULT_HOME, lambda text: AppHelper.callAfter(self.showStatus_, text))
        self.item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        self.menu = NSMenu.alloc().init()
        self.status = self._add("Starting...", None)
        self.status.setEnabled_(False)
        self.menu.addItem_(NSMenuItem.separatorItem())
        self.toggle = self._add("Stop tracking", "toggle:")
        self._add("Recalibrate (10 s check)", "recalibrate:")
        self._add("Full calibration (30 s)", "fullCalibration:")
        self.menu.addItem_(NSMenuItem.separatorItem())
        self._add("Show report", "showReport:")
        self._add("Open log", "openLog:")
        self.debug = self._add("Debug log (next start)", "toggleDebug:")
        self.menu.addItem_(NSMenuItem.separatorItem())
        self._add("Quit GlanceHop", "quit:", "q")
        self.item.setMenu_(self.menu)
        self._icon(True)
        return self

    @objc.python_method
    def _add(self, title, action, key=""):
        item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, key)
        item.setTarget_(self)
        self.menu.addItem_(item)
        return item

    @objc.python_method
    def _icon(self, on: bool) -> None:
        image = NSImage.imageWithSystemSymbolName_accessibilityDescription_("eye" if on else "eye.slash", "GlanceHop")
        image.setTemplate_(True)
        self.item.button().setImage_(image)

    def showStatus_(self, text):
        self.status.setTitle_(text)
        stopped = text == STOPPED or text.startswith("Error")
        self.toggle.setTitle_("Start tracking" if stopped else "Stop tracking")
        self._icon(not stopped)

    @objc.python_method
    def start(self, full=False):
        state = AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeVideo)
        if state == NOT_DETERMINED:
            AVCaptureDevice.requestAccessForMediaType_completionHandler_(
                AVMediaTypeVideo, lambda granted: AppHelper.callAfter(self.cameraAnswered_, (granted, full)))
            return
        self.cameraAnswered_((state == AUTHORIZED, full))

    def cameraAnswered_(self, answer):
        granted, full = answer
        if not granted:
            self.showStatus_("Error: no camera access. Allow GlanceHop in System Settings.")
            subprocess.Popen(["open", CAMERA_SETTINGS])
            return
        self.showStatus_("Starting...")
        self.tracker.start(full)

    def toggle_(self, sender):
        if self.tracker.running:
            self.tracker.stop()
        else:
            self.start()

    def recalibrate_(self, sender):
        self.start()

    def fullCalibration_(self, sender):
        self.start(full=True)

    def showReport_(self, sender):
        subprocess.Popen(["open", "-e", str(self.tracker.report())])

    def openLog_(self, sender):
        self.tracker.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.tracker.log_path.touch()
        subprocess.Popen(["open", "-e", str(self.tracker.log_path)])

    def toggleDebug_(self, sender):
        self.tracker.debug = not self.tracker.debug
        sender.setState_(1 if self.tracker.debug else 0)

    def quit_(self, sender):
        self.tracker.stop()
        NSApplication.sharedApplication().terminate_(None)


def main() -> None:
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    controller = MenuController.alloc().init()
    _request_accessibility()
    controller.start()
    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
