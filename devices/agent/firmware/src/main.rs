#![no_std]
#![no_main]
#![forbid(unsafe_code)]

#[path = "../../scenario.rs"]
mod scenario;

use acton_ai_device::{Stop, TurnKey};
use acton_core::{
    executor::{Scheduler, Task},
    link::{
        Frame, MAX_FRAME_LEN,
        datagram::{Channel, MAX_PACKET_LEN, Role},
    },
    routing::{Error, Exchange},
};
use core::{
    future::{Future, ready},
    pin::pin,
};
use embedded_io::Write;
use esp_hal::{
    Blocking, main,
    time::Instant,
    uart::{Config, Uart},
};
use zeroize::Zeroizing;

esp_bootloader_esp_idf::esp_app_desc!();

type Serial = Uart<'static, Blocking>;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[main]
fn main() -> ! {
    let p = esp_hal::init(esp_hal::Config::default());
    let serial = Uart::new(p.UART0, Config::default()).unwrap();
    #[cfg(feature = "esp32")]
    let mut serial = serial.with_rx(p.GPIO3).with_tx(p.GPIO1);
    #[cfg(feature = "esp32c6")]
    let mut serial = serial.with_rx(p.GPIO17).with_tx(p.GPIO16);
    if run(&mut serial) == Some(()) {
        let _ = serial.write_all(b"ACTON ANSWER 1 1\n");
    } else {
        let _ = serial.write_all(b"ACTON STOP\n");
    }
    loop {
        core::hint::spin_loop();
    }
}

fn run(serial: &mut Serial) -> Option<()> {
    static SCHEDULER: Scheduler<1> = Scheduler::new();
    serial.write_all(b"ACTON AI READY\n").ok()?;
    // A private USB UART or emulator pipe provisions a fresh channel and turn.
    let channel = {
        let mut key = Zeroizing::new([0; 32]);
        read_exact(serial, &mut key[..]).ok()?;
        Channel::new(Role::Device, &key)
    };
    let mut id = [0; 31];
    read_exact(serial, &mut id).ok()?;
    let key = core::str::from_utf8(&id).ok()?.parse::<TurnKey>().ok()?;
    let mut task = pin!(Task::new(scenario::run(Port { serial, channel }, key)));
    {
        let mut runner = SCHEDULER.try_start().ok()?;
        runner.spawn(task.as_mut()).ok()?;
        runner.run().ok()?;
    }
    match task.as_mut().take_output()? {
        Ok((Stop::Answered, 1, true)) => Some(()),
        _ => None,
    }
}

// UART0 is dedicated to this demo. No other task waits on this blocking port.
fn read_exact(serial: &mut Serial, mut bytes: &mut [u8]) -> Result<(), Error> {
    let start = Instant::now();
    while !bytes.is_empty() {
        if start.elapsed().as_millis() >= 10_000 {
            return Err(Error::Timeout);
        }
        if serial.read_ready() {
            let n = serial.read(bytes).map_err(|_| Error::Invalid)?;
            bytes = &mut bytes[n..];
        }
    }
    Ok(())
}

struct Port<'a> {
    serial: &'a mut Serial,
    channel: Channel,
}

impl Port<'_> {
    fn transact(
        &mut self,
        request: Frame<'_>,
        response: &mut [u8; MAX_FRAME_LEN],
    ) -> Result<usize, Error> {
        let mut data = [0; MAX_PACKET_LEN];
        let packet = self.channel.seal(request, &mut data)?;
        let size = u8::try_from(packet.len()).map_err(|_| Error::TooLarge)?;
        self.serial
            .write_all(&[b'P', size])
            .map_err(|_| Error::Unavailable)?;
        self.serial
            .write_all(packet)
            .map_err(|_| Error::Unavailable)?;
        let mut length = [0];
        read_exact(self.serial, &mut length)?;
        // Zero is a test-only signal to discard a reply and resume.
        if length[0] == 0 {
            return Err(Error::Disconnected);
        }
        let reply = data
            .get_mut(..usize::from(length[0]))
            .ok_or(Error::TooLarge)?;
        read_exact(self.serial, reply)?;
        Ok(self.channel.open(reply)?.encode(response)?)
    }
}

impl Exchange for Port<'_> {
    fn exchange(
        &mut self,
        request: Frame<'_>,
        response: &mut [u8; MAX_FRAME_LEN],
    ) -> impl Future<Output = Result<usize, Error>> {
        ready(self.transact(request, response))
    }
}
