from threading import Thread

from squid_serving.stream_buffer import QueueClosedError


class SSEWriter:
    def __init__(self, buffer, write, abort=None):
        self.buffer = buffer
        self.write = write
        self.abort_callback = abort
        self.errors = []
        self.thread = Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def emit(self, event, timeout=None):
        if self.errors:
            raise self.errors[0]

        self.buffer.put(event, timeout=timeout)

    def close(self):
        self.buffer.close()

    def join(self, timeout=None):
        self.thread.join(timeout=timeout)

    def abort(self):
        self.buffer.close()
        if self.abort_callback is not None:
            self.abort_callback()

    def _run(self):
        try:
            while True:
                event = self.buffer.get()
                self.write(event)
        except QueueClosedError:
            return
        except Exception as error:
            self.errors.append(error)
            self.buffer.close()
