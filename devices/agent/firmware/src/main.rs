#![no_std]
#![no_main]
#![forbid(unsafe_code)]

mod flash;

#[path = "../../scenario.rs"]
mod scenario;

use acton_ai_device::{Step, Stop, TurnKey};
use acton_core::{
    executor::{Scheduler, Task},
    link::{
        Frame, MAX_FRAME_LEN,
        datagram::{Channel, MAX_PACKET_LEN, Role},
    },
    routing::{ActorRef, Client, Error, Exchange},
};
use core::{
    future::{Future, ready},
    pin::pin,
};
use embedded_io::Write;
use esp_hal::{
    Blocking,
    flash::Flash,
    main,
    time::Instant,
    uart::{Config, Uart},
};
use scenario::{Boot, Progress};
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
    let mut storage = Flash::new(p.FLASH, Default::default()).ok();
    let banks = storage.as_mut().and_then(|s| flash::Banks::open(s).ok());
    match banks.and_then(|banks| run(&mut serial, banks)) {
        Some((Boot::Start, Progress::Lost(1))) => {
            let _ = serial.write_all(b"REBOOT 1\n");
            let _ = serial.flush();
            esp_hal::system::software_reset();
        }
        Some((Boot::Resume, Progress::Stopped(Stop::Answered, 0))) => {
            let _ = serial.write_all(b"ACTON ANSWER 0\n");
        }
        _ => {
            let _ = serial.write_all(b"ACTON STOP\n");
        }
    }
    loop {
        core::hint::spin_loop();
    }
}

fn run(serial: &mut Serial, banks: flash::Banks<'_>) -> Option<(Boot, Progress)> {
    static SCHEDULER: Scheduler<1> = Scheduler::new();
    serial.write_all(b"ACTON AI FLASH READY\n").ok()?;
    let mut session = [0];
    read_exact(serial, &mut session).ok()?;
    let boot = match session[0] {
        1 => Boot::Start,
        2 => Boot::Resume,
        _ => return None,
    };
    // A private USB UART or emulator pipe provisions a fresh channel and turn.
    let channel = {
        let mut key = Zeroizing::new([0; 32]);
        read_exact(serial, &mut key[..]).ok()?;
        Channel::new(Role::Device, &key)
    };
    let mut id = [0; 31];
    read_exact(serial, &mut id).ok()?;
    let key = core::str::from_utf8(&id).ok()?.parse::<TurnKey>().ok()?;
    let client = Client::<_, 64>::new(Port { serial, channel }, u32::from(session[0])).ok()?;
    let mut host = ActorRef::<Step, _, 64>::remote(&client, scenario::URI).ok()?;
    let mut task = pin!(Task::new(scenario::run(&mut host, key, banks, boot)));
    {
        let mut runner = SCHEDULER.try_start().ok()?;
        runner.spawn(task.as_mut()).ok()?;
        runner.run().ok()?;
    }
    Some((boot, task.as_mut().take_output()?.ok()?))
}

// UART0 is dedicated to this demo. No other task waits on this blocking port.
fn read_exact(serial: &mut Serial, mut bytes: &mut [u8]) -> Result<(), Error> {
    let start = Instant::now();
    while !bytes.is_empty() {
        // The host bounds each inference at 45 seconds. Leave time for
        // journal writes and failover even on a CPU-only model server.
        if start.elapsed().as_millis() >= 55_000 {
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
