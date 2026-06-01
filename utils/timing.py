import time


class Timer:

    def __init__(self):

        self.start_time = None

    def start(self):

        self.start_time = time.time()

    def stop(self):

        elapsed = (

            time.time() -
            self.start_time

        )

        return elapsed