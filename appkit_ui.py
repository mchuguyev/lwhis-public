"""Shared AppKit UI helpers used by the Live and Glossary windows."""

from Foundation import NSOperationQueue, NSThread


def on_main_thread(action):
    if NSThread.isMainThread():
        action()
    else:
        NSOperationQueue.mainQueue().addOperationWithBlock_(action)
