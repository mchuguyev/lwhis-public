"""Single-line log records for messages shown to the user."""


def visible_notice_log_line(surface, title, detail=""):
    return f"[user_notice] surface={str(surface)!r} title={str(title)!r} detail={str(detail)!r}"
