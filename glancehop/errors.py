class GlanceHopError(Exception):
    """An error the user can act on. The CLI prints it without a traceback."""


class CalibrationError(GlanceHopError):
    pass
