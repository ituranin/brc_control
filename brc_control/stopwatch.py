import time

class StopWatch:
    def __init__(self):
        self.startTime = 0
        self.stopTime = 0
        self.finalTime = 0

    def start(self):
        self.startTime = time.perf_counter_ns()
        
    def stop(self):
        self.stopTime = time.perf_counter_ns()
        self.finalTime = self.stopTime - self.startTime
        return self.finalTime / 1_000_000