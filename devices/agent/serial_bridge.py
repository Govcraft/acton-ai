"""Bridge one private, explicitly selected USB serial port to the demo host."""

import os
import select
import sys
import time

import serial


def bridge(port):
    with serial.Serial(port, 115200, timeout=0, write_timeout=2, exclusive=True) as uart:
        uart.dtr = False
        uart.rts = True
        time.sleep(0.1)
        uart.reset_input_buffer()
        uart.rts = False
        while True:
            readable, _, _ = select.select([0, uart], [], [], 60)
            if not readable:
                raise TimeoutError("No activity on the device link")
            if 0 in readable:
                data = os.read(0, 512)
                if not data:
                    return
                uart.write(data)
            if uart in readable:
                sys.stdout.buffer.write(uart.read(512))
                sys.stdout.buffer.flush()


if __name__ == "__main__":
    bridge(sys.argv[1])
